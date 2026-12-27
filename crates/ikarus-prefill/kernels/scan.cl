// Eight-step triangular solve. For block entrance state S, the products
// K*S and Q*S are computed by DPAS in parallel. Causal delta corrections
// and the actual state updates use FP32. No division by decay products.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
kernel void prefill_scan(global float *state,global const float *input,
                         global float *output,uint rows,uint stride){
    uint lane=get_local_id(0)%16,part=get_local_id(0)/16;
    uint h=get_group_id(1),head=(h%16)*128,col=get_group_id(0)*16+lane;
    uint base=h*16384+part*16*128+col;
    local float pred[8][8][16],readout[8][8][16];
    local float kk[8][8],qk[8][8],delta[8][16];
    float16 kept;
    #pragma unroll
    for(uint d=0;d<16;d++)kept[d]=state[base+d*128];
    for(uint t=0;t<rows;t+=8){
        uint count=min(rows-t,8u);
        global const float *x=input+t*stride;
        half8 k,q;
        #pragma unroll
        for(uint i=0;i<8;i++){
            uint at=min(i,count-1)*stride+head+part*16+lane;
            q[i]=convert_half_rte(x[at]);
            k[i]=convert_half_rte(x[at+2048]);
        }
        int8 b=as_int8(convert_half16_rte(kept));
        float8 p=intel_sub_group_f16_f16_matrix_mad_k16(as_short8(k),b,(float8)0);
        float8 y=intel_sub_group_f16_f16_matrix_mad_k16(as_short8(q),b,(float8)0);
        #pragma unroll
        for(uint i=0;i<8;i++){
            pred[part][i][lane]=p[i];
            readout[part][i][lane]=y[i];
        }
        if(part<count){
            // One subgroup per query. Accumulate only the lower triangle.
            for(uint j=0;j<=part;j++){
                float a=0,c=0;
                #pragma unroll
                for(uint d=0;d<128;d+=16){
                    float kj=x[j*stride+head+2048+d+lane];
                    a=fma(kj,x[part*stride+head+2048+d+lane],a);
                    c=fma(kj,x[part*stride+head+d+lane],c);
                }
                a=sub_group_reduce_add(a);
                c=sub_group_reduce_add(c);
                if(lane==0){kk[part][j]=a;qk[part][j]=c;}
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if(part==0){
            float diff[8];
            for(uint i=0;i<count;i++){
                float pre=0,res=0;
                #pragma unroll
                for(uint d=0;d<8;d++){
                    pre+=pred[d][i][lane];
                    res+=readout[d][i][lane];
                }
                for(uint j=0;j<i;j++){
                    float decay=x[j*stride+8224+h];
                    pre=fma(pre,decay,kk[i][j]*diff[j]);
                    res=fma(res,decay,qk[i][j]*diff[j]);
                }
                float decay=x[i*stride+8224+h];
                float z=(x[i*stride+4096+h*128+col]-pre*decay)*x[i*stride+8192+h];
                diff[i]=z;delta[i][lane]=z;
                output[(t+i)*4096+h*128+col]=fma(res,decay,qk[i][i]*z)*0x1.6a09e6p-4f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for(uint i=0;i<count;i++){
            float16 key=vload16(0,x+i*stride+head+2048+part*16);
            kept=fma(key,(float16)delta[i][lane],kept*x[i*stride+8224+h]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for(uint d=0;d<16;d++)state[base+d*128]=kept[d];
}

// -----------------------------------------------------------------------------
// Neon-2: 2-Phasen-Parallel-GDN-Scan (WY-Darstellung, Chunkgröße B=16, 0 Divisionen).
// Phase 1 (prefill_gdn_wy_prep): 100% parallel über alle (Chunks x GDN_V Köpfe) -> berechnet
//   T = (I + A)^{-1}, W = T*diag(beta*D_pre)*K, U = T*diag(beta)*V, Q_sc, K_sc, M_qk, D_prod.
// Phase 2 (prefill_gdn_wy_scan): reiner DPAS-Inter-Chunk-Scan (0 serielle part==0-Schleife,
//   alle 8 SGs arbeiten 100% parallel, 6 DPAS/16 Tokens, 128 Chunks bei 2048 Tokens).
// -----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
kernel void prefill_gdn_wy_prep(
    global const float *input,
    global ushort *w_buf,
    global ushort *q_sc_buf,
    global float *u_buf,
    global ushort *k_sc_buf,
    global float *mqk_buf,
    global float *d_prod_buf,
    uint rows,
    uint stride
) {
    __local float K_slm[16][128];
    __local float Q_slm[16][128];
    __local float A_slm[16][16];
    __local float T_slm[16][16];
    __local float dec_slm[16];
    __local float beta_slm[16];
    __local float dpre_slm[16];
    __local float suf_slm[16];

    const uint tid = get_local_id(0);
    const uint sg = tid >> 4u, lane = tid & 15u;
    const uint h = get_group_id(0);
    const uint chunk = get_group_id(1);
    const uint t0 = chunk * 16u;
    if (t0 >= rows) return;
    const uint count = min(16u, rows - t0);
    const uint head = (h & 15u) * 128u;
    global const float *x = input + (size_t)t0 * stride;

    // 1. Kooperativer Load von Q, K [16, 128] + decay/beta in SLM (V erst in Schritt 4 -> -8 KB SLM!)
    #pragma unroll
    for (uint ti = 0u; ti < 2u; ++ti) {
        const uint r = sg + ti * 8u;
        if (r < count) {
            global const float *xr = x + (size_t)r * stride;
            #pragma unroll
            for (uint d = 0u; d < 128u; d += 16u) {
                Q_slm[r][d + lane] = xr[head + d + lane];
                K_slm[r][d + lane] = xr[head + 2048u + d + lane];
            }
        } else {
            #pragma unroll
            for (uint d = 0u; d < 128u; d += 16u) {
                Q_slm[r][d + lane] = 0.0f;
                K_slm[r][d + lane] = 0.0f;
            }
        }
    }
    if (tid < 16u) {
        dec_slm[tid] = (tid < count) ? x[(size_t)tid * stride + GDN_CONV + GDN_V + h] : 1.0f;
        beta_slm[tid] = (tid < count) ? x[(size_t)tid * stride + GDN_CONV + h] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Präfix-/Suffix-Decay-Produkte + exakt balancierte A[r][j] & M_qk[r][j] (17 Paare/SG)
    if (tid == 0u) {
        float p = 1.0f;
        for (uint i = 0u; i < count; ++i) {
            p *= dec_slm[i];
            dpre_slm[i] = p;
        }
        d_prod_buf[(size_t)chunk * (ulong)GDN_V + h] = p;
        float s = 1.0f;
        for (int i = (int)count - 1; i >= 0; --i) {
            suf_slm[i] = s;
            s *= dec_slm[i];
        }
        for (uint i = count; i < 16u; ++i) {
            dpre_slm[i] = 0.0f;
            suf_slm[i] = 0.0f;
        }
    }
    const size_t mqk_base = ((size_t)chunk * (ulong)GDN_V + h) * 256ul;
    const uint rows2[2] = { sg, 15u - sg };
    #pragma unroll
    for (uint ri = 0u; ri < 2u; ++ri) {
        const uint r = rows2[ri];
        for (uint j = 0u; j <= r; ++j) {
            float kk = 0.0f, qk = 0.0f;
            if (r < count) {
                #pragma unroll
                for (uint d = 0u; d < 128u; d += 16u) {
                    const float kj = K_slm[j][d + lane];
                    kk = fma(kj, K_slm[r][d + lane], kk);
                    qk = fma(kj, Q_slm[r][d + lane], qk);
                }
                kk = sub_group_reduce_add(kk);
                qk = sub_group_reduce_add(qk);
            }
            if (lane == 0u) {
                float drj = 1.0f;
                for (uint m = j + 1u; m <= r; ++m) drj *= dec_slm[m];
                A_slm[r][j] = (r < count && j < r) ? (beta_slm[r] * drj * kk) : 0.0f;
                mqk_buf[mqk_base + r * 16u + j] = (r < count) ? (drj * qk) : 0.0f;
            }
        }
        if (lane > r) {
            A_slm[r][lane] = 0.0f;
            mqk_buf[mqk_base + r * 16u + lane] = 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Parallele Vorwärtssubstitution T = (I + A)^{-1} über alle 16 Spalten in sg == 0
    if (sg == 0u) {
        const uint c = lane;
        for (uint r = 0u; r < 16u; ++r) {
            if (r < c) {
                T_slm[r][c] = 0.0f;
            } else if (r == c) {
                T_slm[r][c] = 1.0f;
            } else {
                float sum = 0.0f;
                for (uint m = c; m < r; ++m) sum = fma(A_slm[r][m], T_slm[m][c], sum);
                T_slm[r][c] = -sum;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. 128 Threads = 128 Dims parallel: W, U, Q_scaled, K_scaled koalesziert ausschreiben
    const uint d = tid;
    const size_t ch_base = ((size_t)chunk * (ulong)GDN_V + h) * 2048ul;
    const size_t sg_blk_base = ch_base + (size_t)sg * 256ul;
    float k_col[16], v_col[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const float kv = K_slm[i][d];
        const float qv = Q_slm[i][d];
        const float vv = (i < count) ? x[(size_t)i * stride + 4096u + h * 128u + d] : 0.0f;
        const float dp = dpre_slm[i];
        const float bt = beta_slm[i];
        k_col[i] = kv * (bt * dp);
        v_col[i] = vv * bt;
        q_sc_buf[sg_blk_base + i * 16u + lane] = as_ushort(convert_half_rte(qv * dp));
        K_slm[i][d] = kv * suf_slm[i];
    }
    for (uint i = 0u; i < 16u; ++i) {
        float w_val = k_col[i];
        float u_val = v_col[i];
        for (uint j = 0u; j < i; ++j) {
            const float tij = T_slm[i][j];
            w_val = fma(tij, k_col[j], w_val);
            u_val = fma(tij, v_col[j], u_val);
        }
        w_buf[sg_blk_base + i * 16u + lane] = as_ushort(convert_half_rte(w_val));
        u_buf[ch_base + i * 128u + d] = u_val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        k_sc_buf[sg_blk_base + r * 16u + lane] = as_ushort(convert_half_rte(K_slm[lane][sg * 16u + r]));
        k_sc_buf[sg_blk_base + 128ul + r * 16u + lane] = as_ushort(convert_half_rte(K_slm[lane][sg * 16u + 8u + r]));
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
kernel void prefill_gdn_wy_scan(
    global float *state,
    global const ushort *w_buf,
    global const ushort *q_sc_buf,
    global const float *u_buf,
    global const ushort *k_sc_buf,
    global const float *mqk_buf,
    global const float *d_prod_buf,
    global float *output,
    uint rows
) {
    // Neon-2 (Phase-13-Port #244): 2-Phasen-SLM-Halbierung (4 statt 8 Slots -> 11 KB SLM!)
    // + mqk Double-Buffer + Prefetch auf Chunk c+1 (exakt bitgleich!).
    __local float red_half[4][32][16]; // [slot 0..3][ws 0..15 | qs 16..31][lane]
    __local float del_slm[16][16];
    __local float mqk_slm[2][16][16];

    const uint lane = get_local_id(0) & 15u;
    const uint part = get_local_id(0) >> 4u;
    const uint h = get_group_id(1);
    const uint col = get_group_id(0) * 16u + lane;
    const uint base = h * 16384u + part * 16u * 128u + col;

    float16 kept;
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) kept[d] = state[base + d * 128u];

    const uint chunks = (rows + 15u) >> 4u;
    if (chunks > 0u) {
        const size_t mqk0 = (size_t)h * 256ul;
        mqk_slm[0][part * 2u][lane] = mqk_buf[mqk0 + (part * 2u) * 16u + lane];
        mqk_slm[0][part * 2u + 1u][lane] = mqk_buf[mqk0 + (part * 2u + 1u) * 16u + lane];
    }
    for (uint chunk = 0u; chunk < chunks; ++chunk) {
        const uint t0 = chunk * 16u;
        const uint count = min(16u, rows - t0);
        const size_t ch_base = ((size_t)chunk * (ulong)GDN_V + h) * 2048ul;
        const size_t sg_blk_base = ch_base + (size_t)part * 256ul;
        const uint cur_p = chunk & 1u;
        const bool more = (chunk + 1u < chunks);
        float mqk_n0 = 0.0f, mqk_n1 = 0.0f;
        if (more) {
            const size_t mqk_nxt = ((size_t)(chunk + 1u) * (ulong)GDN_V + h) * 256ul;
            mqk_n0 = mqk_buf[mqk_nxt + (part * 2u) * 16u + lane];
            mqk_n1 = mqk_buf[mqk_nxt + (part * 2u + 1u) * 16u + lane];
            const size_t nxt_blk = (((size_t)(chunk + 1u) * (ulong)GDN_V + h) * 2048ul) + (size_t)part * 256ul;
            prefetch(w_buf + nxt_blk, 256);
            prefetch(q_sc_buf + nxt_blk, 256);
            prefetch(k_sc_buf + nxt_blk, 256);
        }

        // 1. 4x Hardware-Block-Read + 4x DPAS (W*S und Q_sc*S) auf demselben b = convert_half16_rte(kept)
        const int8 b = as_int8(convert_half16_rte(kept));
        const short8 w0 = as_short8(intel_sub_group_block_read_us8(w_buf + sg_blk_base));
        const short8 w1 = as_short8(intel_sub_group_block_read_us8(w_buf + sg_blk_base + 128ul));
        const short8 q0 = as_short8(intel_sub_group_block_read_us8(q_sc_buf + sg_blk_base));
        const short8 q1 = as_short8(intel_sub_group_block_read_us8(q_sc_buf + sg_blk_base + 128ul));
        const float8 ws0 = intel_sub_group_f16_f16_matrix_mad_k16(w0, b, (float8)0);
        const float8 qs0 = intel_sub_group_f16_f16_matrix_mad_k16(q0, b, (float8)0);
        const float8 ws1 = intel_sub_group_f16_f16_matrix_mad_k16(w1, b, (float8)0);
        const float8 qs1 = intel_sub_group_f16_f16_matrix_mad_k16(q1, b, (float8)0);

        // 2a. Phase 1: Subgroups 0..3 schreiben in red_half[0..3], alle 8 SGs summieren d=0..3
        if (part < 4u) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                red_half[part][i][lane]       = ws0[i];
                red_half[part][i + 8u][lane]  = ws1[i];
                red_half[part][i + 16u][lane] = qs0[i];
                red_half[part][i + 24u][lane] = qs1[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (more) {
            const uint nxt_p = cur_p ^ 1u;
            mqk_slm[nxt_p][part * 2u][lane] = mqk_n0;
            mqk_slm[nxt_p][part * 2u + 1u][lane] = mqk_n1;
        }
        float ws_acc[2], qs_acc[2];
        #pragma unroll
        for (uint ti = 0u; ti < 2u; ++ti) {
            const uint i = part * 2u + ti;
            float ws = 0.0f, qs = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                ws += red_half[d][i][lane];
                qs += red_half[d][i + 16u][lane];
            }
            ws_acc[ti] = ws;
            qs_acc[ti] = qs;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2b. Phase 2: Subgroups 4..7 schreiben in red_half[0..3], alle 8 SGs addieren d=4..7 (exakt bitgleich!)
        if (part >= 4u) {
            const uint sl = part - 4u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                red_half[sl][i][lane]       = ws0[i];
                red_half[sl][i + 8u][lane]  = ws1[i];
                red_half[sl][i + 16u][lane] = qs0[i];
                red_half[sl][i + 24u][lane] = qs1[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (uint ti = 0u; ti < 2u; ++ti) {
            const uint i = part * 2u + ti;
            float ws = ws_acc[ti], qs = qs_acc[ti];
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                ws += red_half[d][i][lane];
                qs += red_half[d][i + 16u][lane];
            }
            del_slm[i][lane] = (i < count) ? (u_buf[ch_base + i * 128u + col] - ws) : 0.0f;
            qs_acc[ti] = qs;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Paralleler Output O = (Q_sc*S + mqk_slm*Delta) * 1/sqrt(128) (qs_acc direkt aus Registern!)
        #pragma unroll
        for (uint ti = 0u; ti < 2u; ++ti) {
            const uint i = part * 2u + ti;
            if (i < count) {
                float qs = qs_acc[ti];
                for (uint j = 0u; j <= i; ++j) qs = fma(mqk_slm[cur_p][i][j], del_slm[j][lane], qs);
                output[(size_t)(t0 + i) * (ulong)GDN_OUT + h * 128u + col] = qs * 0x1.6a09e6p-4f;
            }
        }

        // 4. Zustandsupdate per 2x Hardware-Block-Read + 2x DPAS: kept = d_prod * kept + K_sc^T * Delta
        const short8 a_lo = as_short8(intel_sub_group_block_read_us8(k_sc_buf + sg_blk_base));
        const short8 a_hi = as_short8(intel_sub_group_block_read_us8(k_sc_buf + sg_blk_base + 128ul));
        int8 b_del;
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            b_del[p] = as_int(convert_half2_rte((float2)(del_slm[2u * p][lane], del_slm[2u * p + 1u][lane])));
        }
        const float d_prod = d_prod_buf[(size_t)chunk * (ulong)GDN_V + h];
        kept.lo = intel_sub_group_f16_f16_matrix_mad_k16(a_lo, b_del, kept.lo * d_prod);
        kept.hi = intel_sub_group_f16_f16_matrix_mad_k16(a_hi, b_del, kept.hi * d_prod);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) state[base + d * 128u] = kept[d];
}
