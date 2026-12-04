"""Shared model-shape CSA implementation used by eager and ACL Graph adapters."""
import torch
import torch_npu
import catlass.tla as tla
import qsmla_csa as csa
from csa_flat_binding import typed_binding
from pathlib import Path
from importlib.metadata import version
import struct

base = csa.base


@tla.jit
def _stage_page(src, dst, page, raw, ready, computed, free, dest_page=None):
    pitch = 672
    origin = page.to(tla.Int64) * tla.Int64(128 * 648)
    output_page = page if tla.const_expr(dest_page is None) else dest_page
    target = output_page.to(tla.Int64) * tla.Int64(128 * pitch)
    payload = src.ptr + origin
    stag = base._matrix_tensor(tla.recast_ptr(raw,dtype=tla.UInt32),128,160,168,1,tla.arch.RowMajor)
    data = base._matrix_tensor(tla.recast_ptr(payload,dtype=tla.UInt32),128,160,160,1,tla.arch.RowMajor)
    tla.copy(stag,data)
    # One vector register expands eight complete token scales into eight strided blocks.
    codes = base._vector_tensor(raw+128*pitch,128*8,1)
    tla.copy(codes,base._vector_tensor(payload+128*640,128*8,1))
    base._signal_pipe(ready)
    packed_codes = base._matrix_tensor(raw+128*pitch,16,64,64,1,tla.arch.RowMajor)
    expanded_scales = base._matrix_tensor(tla.recast_ptr(raw+640,dtype=tla.UInt32),16,64,8*168,1,tla.arch.RowMajor)
    with tla.vec.func(mode='simd'):
        unpack=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK4_B8)
        interleave=tla.params.BlockStoreParams(block_stride=21)
        mask=tla.create_mask(pattern=tla.mask.ALL,dtype=tla.Int32)
        for stripe in tla.range(16):
            w=base._matrix_tile(packed_codes,stripe,0,1,64).load(params=unpack).bitcast(tla.Int32)
            valid=tla.bitwise_and(w,tla.full(255,dtype=tla.Int32))
            target_regs=base._matrix_tile(expanded_scales,stripe,0,1,64)
            target_regs.store(base._mode2_e8_bits(valid).bitcast(tla.UInt32),params=interleave,mask=mask)
    base._signal_pipe(computed)
    tla.copy(base._vector_tensor(tla.recast_ptr(dst.ptr+target,dtype=tla.UInt32),128*168,1),
             base._vector_tensor(tla.recast_ptr(raw,dtype=tla.UInt32),128*168,1))
    base._signal_pipe(free)


@tla.kernel
def stage_pools(ori:tla.Tensor,cmp:tla.Tensor,op:tla.Tensor,cp:tla.Tensor,opages:tla.Int32,cpages:tla.Int32):
    raw=tla.allocate(128*(672+8),tla.UInt8,tla.AddressSpace.ub,256)
    ready=tla.flag('stage_inputs',tla.arch.MTE2,tla.arch.VECTOR,id=0)
    computed=tla.flag('stage_vectors',tla.arch.VECTOR,tla.arch.MTE3,id=0)
    free=tla.flag('stage_reuse',tla.arch.MTE3,tla.arch.MTE2,id=0)
    with tla.vector():
        for page in tla.range(tla.arch.block_idx(),opages+cpages,tla.arch.block_num()):
            if page<opages:
                _stage_page(ori,op,page,raw,ready,computed,free)
            else:
                _stage_page(cmp,cp,page-opages,raw,ready,computed,free)


@tla.jit
def _ori_base(olen, ow, count):
    bounded = olen if olen <= ow * 128 else ow * 128
    last = (bounded + 127) // 128 if bounded > 0 else 0
    return last - count if last > count else 0


@tla.kernel
def stage_sequence(ori: tla.Tensor, cmp: tla.Tensor, op: tla.Tensor, cp: tla.Tensor,
                   ot: tla.Tensor, ct: tla.Tensor, ol: tla.Tensor,
                   ow: tla.Int32, cw: tla.Int32, count: tla.Int32, opages: tla.Int32, cpages: tla.Int32):
    raw = tla.allocate(128*(672+8), tla.UInt8, tla.AddressSpace.ub, 256)
    ready = tla.flag('mapped_inputs', tla.arch.MTE2, tla.arch.VECTOR, id=0)
    computed = tla.flag('mapped_vectors', tla.arch.VECTOR, tla.arch.MTE3, id=0)
    free = tla.flag('mapped_reuse', tla.arch.MTE3, tla.arch.MTE2, id=0)
    with tla.vector():
        lengths = base._vector_tensor(ol.ptr, 1, 1)
        first = _ori_base(lengths[0], ow, count)
        ori_table = base._vector_tensor(ot.ptr, ow, 1)
        cmp_table = base._vector_tensor(ct.ptr, cw, 1)
        for dest in tla.range(tla.arch.block_idx(), count+cw, tla.arch.block_num()):
            if dest < count:
                page = ori_table[first+dest]
                if page >= 0 and page < opages:
                    _stage_page(ori, op, page, raw, ready, computed, free, dest_page=dest)
            else:
                slot = dest-count
                page = cmp_table[slot]
                if page >= 0 and page < cpages:
                    _stage_page(cmp, cp, page, raw, ready, computed, free, dest_page=slot)


@tla.jit
def _bucket_sparse_addresses(dst, ids, histogram, reorder, slots, cpages, fit_bands: tla.Constexpr[bool], adaptive: tla.Constexpr[bool] = False):
    """Group a query's 2,048 physical CMP rows by address after all masks are applied."""
    # Count each address band independently in 64 lanes. The lane number
    # is part of every histogram address, so scatter stores never alias.
    phys=base._vector_tensor(tla.recast_ptr(dst+128,dtype=tla.Int32),2048,1)
    rank=base._vector_tensor(tla.recast_ptr(ids+128,dtype=tla.Int32),2048,1)
    hist=base._vector_tensor(histogram,slots//2,1)
    ordered=base._vector_tensor(reorder,2048,1)
    # Fit up to sixteen address groups to the physical pool for short prefill.
    shift = 21
    if tla.const_expr(adaptive):
        shift = 18 if cpages <= 24576 else 19 if cpages <= 49152 else 20 if cpages <= 98304 else 21
    if tla.const_expr(fit_bands):
        pages_per_band = 1 << (shift - 7)
        live_bands = (cpages + pages_per_band-1) // pages_per_band
        top_band = live_bands if live_bands < 15 else 15
        band_count = top_band+1
    else:
        band_count = 16
    with tla.vec.func(mode='simd'):
        lane=tla.arange(dtype=tla.Int32)
        zero=tla.full(0,dtype=tla.Int32)
        last=tla.full(63,dtype=tla.Int32)
        low=tla.full(15,dtype=tla.Int32)
        for initial_bin in tla.range(band_count):
            base._vector_view(hist,initial_bin,64).store(zero)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
        for input_block in tla.range(32):
            v_in=base._vector_view(phys,input_block,64).load()
            which_band_in=tla.bitwise_and(tla.shift_right(v_in,shift),low)
            if tla.const_expr(fit_bands):
                which_band_in=tla.min(which_band_in,tla.full(top_band,dtype=tla.Int32))
            dst_lane_in=tla.shift_left(which_band_in,6)+lane
            lane_ordinal=tla.gather(hist,dst_lane_in)
            base._vector_view(rank,input_block,64).store(lane_ordinal)
            tla.scatter(hist,lane_ordinal+1,dst_lane_in.bitcast(tla.UInt32))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
        base_index=zero
        for band in tla.range(band_count):
            view=base._vector_view(hist,band,64)
            counts=view.load()
            total=counts
            # Exclusive prefix within the bin, then offset by the earlier bins.
            for step in base.static_range(6):
                offset = 1 << step
                ix = tla.bitwise_and(lane-offset,last)
                prefix_live = tla.cmp(lane,tla.full(offset,dtype=tla.Int32),mode='ge')
                total = total + tla.where(prefix_live,tla.gather(total,ix),zero)
            view.store(base_index+total-counts)
            base_index=base_index+tla.gather(total,last)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
        for chunk in tla.range(32):
            v=base._vector_view(phys,chunk,64).load()
            which_band=tla.bitwise_and(tla.shift_right(v,shift),low)
            if tla.const_expr(fit_bands):
                which_band=tla.min(which_band,tla.full(top_band,dtype=tla.Int32))
            dst_lane=tla.shift_left(which_band,6)+lane
            position=tla.gather(hist,dst_lane)+base._vector_view(rank,chunk,64).load()
            tla.scatter(ordered,v,position.bitcast(tla.UInt32))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)


@tla.jit
def _resolve_scale_words(cmp, physical, desc, rows, slots, row):
    # Match the order used by paired DMA for two live, distinct rows within stride range.
    source=base._vector_tensor(tla.recast_ptr(physical,dtype=tla.Int32),2048,1)
    words=base._vector_tensor(tla.recast_ptr(cmp.ptr,dtype=tla.UInt32),tla.Int64(1<<33),1)
    width=slots+128
    offset=(rows*width+2*(row*width+128))
    codes=base._vector_tensor(tla.recast_ptr(desc.ptr+offset,dtype=tla.UInt32),4096,1)
    max_delta = base._MODE2_PAIR_MAX_DELTA
    with tla.vec.func(mode='simt',thread_block_dim=256):
        tid,_,_=tla.arch.thread_idx()
        for pos in tla.range(tid,slots,256):
            phys=source[pos]
            other=source[pos^1]
            if phys>=0 and other>=0 and phys-other<max_delta and other-phys<max_delta:
                if ((pos%2==0 and phys>other) or (pos%2!=0 and phys<other)):
                    phys=other
            lo=tla.UInt32(0)
            hi=tla.UInt32(0)
            if phys>=0:
                address=phys.to(tla.Int64)
                word=address*tla.Int64(2)+(address//tla.Int64(128)+tla.Int64(1))*tla.Int64(20480)
                lo=words[word]
                hi=words[word+tla.Int64(1)]
            codes[pos*2]=lo
            codes[pos*2+1]=hi


@tla.jit
def _canonicalize_full_prefix(ids, coverage, flags, slots, end, count):
    # An exact set check proves that every visible logical token occurs once.
    # Duplicate or missing indices keep their original order and multiplicity.
    numbers=base._vector_tensor(ids,slots,1)
    marked=base._vector_tensor(coverage,slots,1)
    flag=base._vector_tensor(flags,64,1)
    with tla.vec.func(mode='simd'):
        zero=tla.full(0,dtype=tla.Int32)
        one=tla.full(1,dtype=tla.Int32)
        upper=tla.full(end,dtype=tla.Int32)
        lane=tla.arange(dtype=tla.Int32)
        for k in tla.range(slots//64):
            base._vector_view(marked,k,64).store(zero)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_STORE)
        for j in tla.range(slots//64):
            token=base._vector_view(numbers,j,64).load()
            requested=tla.cmp(lane+j*64,tla.full(count,dtype=tla.Int32),mode='lt')
            valid=tla.cmp(token.bitcast(tla.UInt32),upper.bitcast(tla.UInt32),mode='lt',mask=requested)
            tla.scatter(marked,one,token.bitcast(tla.UInt32),mask=valid)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
        missing=zero
        for k2 in tla.range(slots//64):
            required=tla.cmp(lane+k2*64,upper,mode='lt')
            val=base._vector_view(marked,k2,64).load()
            missing=tla.max(missing,tla.where(required,one-val,zero))
        any_missing=missing.reduce(tla.ReductionOp.MAX,mask=tla.create_mask(pattern=tla.mask.ALL,dtype=tla.Int32))
        flag.store(any_missing,mask=tla.update_mask(1,dtype=tla.Int32)[0])
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
        scalar=base._vector_view(flag,0,1).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
        full=tla.cmp(scalar,zero,mode='eq')
        full=tla.cmp(tla.full(count,dtype=tla.Int32),upper,mode='eq',mask=full)
        flag.store(tla.where(full,one,zero))
        for ord_block in tla.range(slots//64):
            entry=base._vector_view(numbers,ord_block,64)
            entry.store(tla.where(full,lane+ord_block*64,entry.load()))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)


@tla.kernel
def resolve_model(ot: tla.Tensor, ct: tla.Tensor, idx: tla.Tensor, desc: tla.Tensor,
                  ol: tla.Tensor, cl: tla.Tensor, cmp: tla.Tensor, rows: tla.Int32, batch: tla.Int32,
                  first: tla.Int32, span: tla.Int32, packed_span: tla.Int32, query_base: tla.Int32,
                  ow: tla.Int32, cw: tla.Int32,
                  opages: tla.Int32, cpages: tla.Int32, slots: tla.Int32,
                  compact_pages: tla.Constexpr[bool], address_bands: tla.Constexpr[bool] = False, window_pages: tla.Constexpr[bool] = False, mapped: tla.Constexpr[bool] = False, adaptive: tla.Constexpr[bool] = False, with_scales: tla.Constexpr[bool] = False, detect_dense: tla.Constexpr[bool] = False):
    if tla.const_expr(window_pages):
        otu = tla.allocate(16, tla.Int32, tla.AddressSpace.ub, 256)
    else:
        otu = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
    ctu = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
    ids = tla.allocate(2176, tla.Int32, tla.AddressSpace.ub, 256)
    dst = tla.allocate(2176, tla.UInt32, tla.AddressSpace.ub, 256)
    tmp = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    if tla.const_expr(detect_dense):
        coverage=tla.allocate(2048,tla.Int32,tla.AddressSpace.ub,256)
    if tla.const_expr(address_bands):
        histogram = tla.allocate(1024,tla.Int32,tla.AddressSpace.ub,256)
        reorder = tla.allocate(2048,tla.Int32,tla.AddressSpace.ub,256)
    read = tla.flag('model_read', tla.arch.MTE2, tla.arch.VECTOR, id=0)
    scan = tla.flag('model_scan', tla.arch.VECTOR, tla.arch.SCALAR, id=0)
    done = tla.flag('model_done', tla.arch.VECTOR, tla.arch.MTE3, id=0)
    drain = tla.flag('model_drain', tla.arch.MTE3, tla.arch.VECTOR, id=0)
    free = tla.flag('model_free', tla.arch.VECTOR, tla.arch.MTE2, id=0)
    with tla.vector():
        ov = base._vector_tensor(ol.ptr, batch, 1)
        cv = base._vector_tensor(cl.ptr, batch, 1)
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            logical = first + row
            sequence = logical // packed_span
            rel = query_base + logical % packed_span - span + 1
            # Bound addresses even if the caller accidentally supplies an invalid length.
            olen = ov[sequence]
            clen = cv[sequence]
            oend = (olen if olen <= ow * 128 else ow * 128) + rel
            cend = (clen if clen <= cw * 128 else cw * 128) + rel
            oend = oend if oend > 0 else 0
            cend = cend if cend > 0 else 0
            if tla.const_expr(mapped):
                # The earliest query can reach at most span+127 preceding ORI tokens.
                width = (span+127)//128 + 2
                kept = ow if ow < width else width
                begin = _ori_base(olen, ow, kept)
                window_end = oend - begin*128 if oend > begin*128 else 0
            elif tla.const_expr(window_pages):
                # A 128-token sliding window spans at most two neighboring pages.
                # Copy 16 table entries covering both, including a boundary between aligned groups.
                start_token = oend - 128 if oend > 128 else 0
                aligned_page = (start_token // 1024) * 8
                first_page = aligned_page if aligned_page <= ow - 16 else ow - 16
                window_end = oend - first_page * 128
                tla.copy(base._vector_tensor(otu,16,1),base._vector_tensor(ot.ptr+sequence*ow+first_page,16,1))
            else:
                window_end = oend
            if row < tla.arch.block_num() or (first+row-tla.arch.block_num())//packed_span != sequence:
                if tla.const_expr(mapped):
                    tla.copy(base._vector_tensor(otu,kept,1),base._vector_tensor(ot.ptr+sequence*ow+begin,kept,1))
                elif tla.const_expr(not window_pages):
                    tla.copy(base._vector_tensor(otu,ow,1),base._vector_tensor(ot.ptr+sequence*ow,ow,1))
                tla.copy(base._vector_tensor(ctu,cw,1),base._vector_tensor(ct.ptr+sequence*cw,cw,1))
                if tla.const_expr(compact_pages):
                    # The copy destination is indexed by logical page. The source
                    # table still controls validity, including on graph replay.
                    base._signal_pipe(read)
                    table = base._vector_tensor(ctu, cw, 1)
                    with tla.vec.func(mode='simd'):
                        logical_page = tla.arange(dtype=tla.Int32)
                        source_limit = tla.full(cpages, dtype=tla.Int32).bitcast(tla.UInt32)
                        invalid = tla.full(-1, dtype=tla.Int32)
                        for block in tla.range((cw + base.VL-1) // base.VL):
                            entry = base._vector_view(table, block, base.VL)
                            physical = entry.load().bitcast(tla.UInt32)
                            valid = tla.cmp(physical, source_limit, mode='lt')
                            entry.store(tla.where(valid, logical_page, invalid))
                            logical_page = logical_page + base.VL
                        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                if tla.const_expr(mapped):
                    ori_window = base._vector_tensor(otu, kept, 1)
                    with tla.vec.func(mode='simd'):
                        mapped_page = tla.arange(dtype=tla.Int32)
                        ori_limit = tla.full(opages,dtype=tla.Int32).bitcast(tla.UInt32)
                        invalid = tla.full(-1,dtype=tla.Int32)
                        for block in tla.range((kept+base.VL-1)//base.VL):
                            entry = base._vector_view(ori_window,block,base.VL)
                            valid = tla.cmp(entry.load().bitcast(tla.UInt32),ori_limit,mode='lt')
                            entry.store(tla.where(valid,mapped_page,invalid))
                            mapped_page = mapped_page + base.VL
                        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
            tla.copy(base._vector_tensor(ids+128,slots,1),base._vector_tensor(idx.ptr+row*2048,slots,1))
            base._signal_pipe(read)
            ov_ids = base._vector_tensor(ids,128,1)
            cv_ids = base._vector_tensor(ids+128,slots,1)
            stop = base._vector_tensor(tmp,64,1)
            with tla.vec.func(mode='simd'):
                lanes = tla.arange(dtype=tla.Int32)
                miss = tla.full(slots,dtype=tla.Int32)
                first_bad = miss
                pos = lanes
                for i in tla.range(slots//base.VL):
                    token = base._vector_view(cv_ids,i,base.VL).load()
                    first_bad = tla.min(first_bad,tla.where(tla.cmp(token,tla.full(-1,dtype=tla.Int32),mode='eq'),pos,miss))
                    pos = pos + base.VL
                stop.store(first_bad.reduce(tla.ReductionOp.MIN,mask=tla.create_mask(pattern=tla.mask.ALL,dtype=tla.Int32)),mask=tla.update_mask(1,dtype=tla.Int32)[0])
                for j in base.static_range(128//base.VL):
                    base._vector_view(ov_ids,j,base.VL).store(lanes+(window_end-128+j*base.VL))
                tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
            base._signal_pipe(scan)
            limit = stop[0]
            count = limit if limit < cend else cend
            if tla.const_expr(detect_dense):
                _canonicalize_full_prefix(ids+128,coverage,tmp,slots,cend,count)
            # Nonempty layout is needed for the gather, even when no lane is live.
            base._mode2_resolve_records(ids,otu,dst,None,None,window_end if window_end > 0 else 1,kept if tla.const_expr(mapped) else opages,128,False)
            base._mode2_resolve_records(ids+128,ctu,dst+128,None,count,cend if cend > 0 else 1,cw if tla.const_expr(compact_pages) else cpages,slots,False)
            if tla.const_expr(address_bands):
                _bucket_sparse_addresses(dst,ids,histogram,reorder,slots,cpages,window_pages,adaptive)
            if tla.const_expr(with_scales):
                if tla.const_expr(address_bands):
                    _resolve_scale_words(cmp,reorder,desc,rows,slots,row)
                else:
                    _resolve_scale_words(cmp,dst+128,desc,rows,slots,row)
            base._signal_pipe(done)
            ptr = tla.recast_ptr(desc.ptr+row*(slots+128),dtype=tla.UInt32)
            if tla.const_expr(address_bands):
                tla.copy(base._vector_tensor(ptr,128,1),base._vector_tensor(dst,128,1))
                tla.copy(base._vector_tensor(tla.recast_ptr(ptr+128,dtype=tla.Int32),slots,1),
                         base._vector_tensor(reorder,slots,1))
            else:
                tla.copy(base._vector_tensor(ptr,slots+128,1),base._vector_tensor(dst,slots+128,1))
            if tla.const_expr(detect_dense):
                tla.copy(base._vector_tensor(desc.ptr+rows*(slots+128)+row*8,8,1),base._vector_tensor(tmp,8,1))
            base._signal_pipe(drain)
            base._signal_pipe(free)


_lib = torch.library.Library('qsmla_csa_model', 'DEF')
_lib.define('attention(Tensor q, Tensor ori, Tensor cmp, Tensor ot, Tensor ct, Tensor idx, Tensor ol, Tensor cl, bool lse=False, float? softmax_scale=None) -> (Tensor, Tensor)')
_lib.define('_compile_kernel(Tensor q, Tensor metadata, Tensor pool, int kind) -> (int, int)')
_live_modules = []


@torch.library.register_fake('qsmla_csa_model::attention')
def _shapes(q, ori, cmp, ot, ct, idx, ol, cl, lse=False, softmax_scale=None):
    return q.new_empty((q.shape[0],64,512)), q.new_empty((1,q.shape[0],64) if lse else (0,),dtype=torch.float32)


@torch.library.impl(_lib, '_compile_kernel', 'PrivateUse1')
def _compile_kernel(q, metadata, pool, kind):
    """Prepare one device binary on demand. Only the host ABI is specialized here."""
    if version('ascend-catlass-dsl') != '2.2.1':
        raise RuntimeError('The native CSA host bindings require ascend-catlass-dsl 2.2.1')
    if kind == 18:
        kernel, constants = stage_sequence, ()
        dtypes, values, scalar_format = [torch.uint8]*4+[torch.int32]*3, list(range(31,36)), '<5i'
    elif kind == 12:
        kernel, constants = stage_pools, ()
        dtypes, values, scalar_format = [torch.uint8] * 4, [31,37], '<2i'
    elif kind in (0, 1, 6, 10, 16, 20, 22, 24, 26, 32, 40):
        kernel = resolve_model
        constants = (kind in (1,16), kind in (6,10,22,24,26,32), kind in (10,24,26,32), kind == 16, kind in (26,32), kind in (20,22,24,32), kind==40)
        dtypes = [torch.int32] * 6 + [torch.uint8]
        values = list(range(31, 42))
        scalar_format = '<11i'
    else:
        fixed = kind >= 4
        want_lse = bool(kind % 2)
        kernel = csa.csa_fixed_kernel if fixed else csa.csa_kernel
        constants = (want_lse, False, kind in (8,9,30,31), (2 if kind in (30,31,48,49) else int(kind in (14,15))),kind in (42,43),kind in (46,47,48,49)) if fixed else (True, want_lse)
        dtypes = [torch.bfloat16, torch.uint8, torch.uint8, torch.int32, torch.bfloat16, torch.float32]
        if fixed:
            dtypes.append(torch.float32)
        values = [0.25, 31, 37] if fixed else [0.25, 31, 37, 41, 43, -47]
        scalar_format = '<f2i' if fixed else '<f5i'
    tensors = [torch.empty((i+17,), dtype=dtype, device=q.device) for i, dtype in enumerate(dtypes)]
    typed = [typed_binding(t) for t in tensors]
    scalars = [tla.Float32(x) if isinstance(x,float) else tla.Int32(x) for x in values]
    compiled = tla.compile(kernel, *typed, *scalars, *constants, options=base.NPU_ARCH)
    executor = compiled._get_executor()
    abi = b''.join(struct.pack('<13Q', t.data_ptr(), t.data_ptr(), 0, t.numel(), 1, 1, 1, 1, 1, 1, 1,
                               t.numel(), 1) for t in tensors) + struct.pack(scalar_format, *values)
    abi += bytes(-len(abi) % 8)
    reference = compiled.execution_args.generate_launch_payload((*typed, *scalars))
    config = compiled.jit_module.print_config
    if (abi != reference or config.uses_tensor_print or config.uses_scalar_print or config.print_argument_layout
            or compiled.max_ub_bytes != 0):
        raise RuntimeError(f'Unexpected Catlass host ABI for {kernel}: adapter={len(abi)}, compiler={len(reference)}')
    _live_modules.append(compiled)
    return executor.function_handle, base._cube_cores(q.device)


torch.ops.load_library(str(Path(__file__).with_name('qsmla_host.so')))
_operator = torch.ops.qsmla_csa_model.attention.default


def attention(q, ori, cmp, ot, ct, idx, ol, cl, lse=False, softmax_scale=None):
    return _operator(q, ori, cmp, ot, ct, idx, ol, cl, lse, softmax_scale)


# Retain the callable used by direct model integrations.
run_model_csa = attention
