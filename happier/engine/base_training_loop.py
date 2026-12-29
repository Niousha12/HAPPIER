import os

import torch
from tqdm import tqdm

import happier.lib as lib


def _calculate_loss_and_backward(
    config,
    net,
    batch,
    relevance_fn,
    criterion,
    optimizer,
    scaler,
    epoch,
):
    with torch.cuda.amp.autocast(enabled=(scaler is not None)):
        di = net(batch["image"].cuda())
        labels = batch["label"].cuda()

        logs = {}
        losses = []
        for crit, weight in criterion:
            loss = crit(
                di,
                labels,
                relevance_fn=relevance_fn,
                indexes=batch["index"].cuda()
            )

            loss = loss.mean()
            losses.append(weight * loss)

            logs[f"{crit.__class__.__name__}_l{crit.hierarchy_level}"] = loss.item()

    total_loss = sum(losses)
    if scaler is None:
        total_loss.backward()
    else:
        scaler.scale(total_loss).backward()

    logs["total_loss"] = total_loss.item()
    _ = [loss.detach_() for loss in losses]
    total_loss.detach_()
    return logs


def _calculate_loss_and_backward_chunked(
    config,
    net,
    batch,
    relevance_fn,
    criterion,
    optimizer,
    scaler,
    epoch,
    sub_batch_size,
):
    """
    Same gradients as `_calculate_loss_and_backward`, with a much smaller activation memory
    (gradient caching): the ranking loss is computed on the embeddings of the *full* batch,
    but the backbone is run on sub-batches of size `sub_batch_size`.
      1. embed all sub-batches without graph,
      2. compute the losses on the full batch and backprop down to the embeddings,
      3. re-embed each sub-batch with graph and backprop the cached embedding gradients.
    With frozen BatchNorm (`resnet_ln`) the gradients are exactly those of the full batch.
    With trainable BatchNorm, the batch statistics are those of each sub-batch ("ghost" BN of
    size `sub_batch_size`); both passes see the same statistics so the gradients are exact for
    that model, and the running statistics are only updated once (during the second pass).
    """
    images = batch["image"]
    chunks = list(torch.split(torch.arange(images.size(0)), sub_batch_size))

    # BN layers in train mode: do not update running stats during the first (no-graph) pass
    bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training]
    momentums = [m.momentum for m in bns]
    tracked = [m.num_batches_tracked.clone() for m in bns]
    for m in bns:
        m.momentum = 0.
    with torch.no_grad():
        di = torch.cat([net(images[idx].cuda(non_blocking=True)) for idx in chunks])
    for m, mom, nbt in zip(bns, momentums, tracked):
        m.momentum = mom
        m.num_batches_tracked.copy_(nbt)
    di = di.detach().requires_grad_(True)

    with torch.cuda.amp.autocast(enabled=(scaler is not None)):
        labels = batch["label"].cuda()

        logs = {}
        losses = []
        for crit, weight in criterion:
            loss = crit(
                di,
                labels,
                relevance_fn=relevance_fn,
                indexes=batch["index"].cuda()
            )

            loss = loss.mean()
            losses.append(weight * loss)

            logs[f"{crit.__class__.__name__}_l{crit.hierarchy_level}"] = loss.item()

    total_loss = sum(losses)
    if scaler is None:
        total_loss.backward()
    else:
        scaler.scale(total_loss).backward()

    # accumulate in (at least) fp32: di.grad is fp16 under autocast
    dtype = torch.promote_types(di.grad.dtype, torch.float32)
    emb_grad = di.grad.to(dtype)
    for idx in chunks:
        out = net(images[idx].cuda(non_blocking=True))
        (out.to(dtype) * emb_grad[idx.to(emb_grad.device)]).sum().backward()

    logs["total_loss"] = total_loss.item()
    _ = [loss.detach_() for loss in losses]
    total_loss.detach_()
    return logs


def base_training_loop(
    config,
    net,
    loader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    epoch,
):
    meter = lib.DictAverage()
    net.train()
    net.zero_grad()

    sub_batch_size = config.experience.get("sub_batch_size", None)
    if (sub_batch_size is not None) and (not config.model.freeze_batch_norm):
        lib.LOGGER.warning(f"sub_batch_size={sub_batch_size} with trainable BatchNorm: BN statistics are computed per sub-batch")

    iterator = tqdm(loader, disable=os.getenv('TQDM_DISABLE'))
    for i, batch in enumerate(iterator):
        if sub_batch_size is None:
            logs = _calculate_loss_and_backward(
                config,
                net,
                batch,
                loader.dataset.compute_relevance_on_the_fly,
                criterion,
                optimizer,
                scaler,
                epoch,
            )
        else:
            logs = _calculate_loss_and_backward_chunked(
                config,
                net,
                batch,
                loader.dataset.compute_relevance_on_the_fly,
                criterion,
                optimizer,
                scaler,
                epoch,
                sub_batch_size,
            )

        if config.experience.record_gradient:
            if scaler is not None:
                for opt in optimizer.values():
                    scaler.unscale_(opt)

            logs["gradient_norm"] = lib.get_gradient_norm(net)

        if config.experience.gradient_clipping_norm is not None:
            if (scaler is not None) and (not config.experience.record_gradient):
                for opt in optimizer.values():
                    scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.experience.gradient_clipping_norm)

        for key, opt in optimizer.items():
            if (
                (config.experience.warmup_step is not None)
                and (config.experience.warmup_step >= epoch)
                and (key in config.experience.warmup_keys)
            ):
                if i == 0:
                    lib.LOGGER.warning("Warmimg UP")
                continue
            if scaler is None:
                opt.step()
            else:
                scaler.step(opt)

        for crit, _ in criterion:
            if hasattr(crit, 'update'):
                crit.update(scaler)

        net.zero_grad()
        _ = [crit.zero_grad() for crit, w in criterion]

        for sch in scheduler["on_step"]:
            sch.step()

        if scaler is not None:
            scaler.update()

        meter.update(logs)
        if not os.getenv('TQDM_DISABLE'):
            iterator.set_postfix(meter.avg)
        else:
            if (i + 1) % config.experience.print_freq == 0:
                lib.LOGGER.info(f'Iteration : {i}/{len(loader)}')
                for k, v in logs.items():
                    lib.LOGGER.info(f'Loss: {k}: {v} ')

        if config.experience.DEBUG:
            if (i+1) > int(config.experience.DEBUG):
                break

    for crit, _ in criterion:
        if hasattr(crit, 'optimize_proxies'):
            crit.optimize_proxies(loader.dataset.compute_relevance_on_the_fly)

    return meter.avg
