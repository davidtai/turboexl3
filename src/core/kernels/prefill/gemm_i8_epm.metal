            // MCG (i8m_helpers.metal): z = EXL3PF_Q8M_S v, the codebook's one scale, no offset (xsum unread); I8F (the red
            // checks' planted fault, prefill.Options.int8_fault; 0 served) rebuilds at a scale 127 / 120 off
            if (m < rows) z[ulong(row0 + m) * ulong(NDC) + ulong(n0 + tn + int(ids[0]))] = half(v * ((I8F != 0) ? EXL3PF_Q8M_S * (127.0f / 120.0f) : EXL3PF_Q8M_S));
