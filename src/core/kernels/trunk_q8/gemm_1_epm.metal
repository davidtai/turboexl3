        // MCG (prefill/i8m_helpers.metal): z = EXL3PF_Q8M_S sx[m] (xq[m] . wq[n]), the codebook's one scale, no offset
        // (xsum unread); I8F (the red checks' planted fault, Config.pf_int8_fault; 0 served) rebuilds at a scale 127 / 120 off
        zt[int(ids[1]) * BN + int(ids[0])] = half(float(ct[i]) * sx[m] * ((I8F != 0) ? EXL3PF_Q8M_S * (127.0f / 120.0f) : EXL3PF_Q8M_S));
