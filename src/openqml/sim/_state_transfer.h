/* Included by _cpu_kernels.c. A frame holds two bond densities followed by
 * one path amplitude. Only the reverse sweep needs the whole forward tape. */
static inline Complex transfer_conj(Complex a)
{
    a.imag = -a.imag;
    return a;
}

static inline double transfer_norm2(Complex a)
{
    return a.real * a.real + a.imag * a.imag;
}

static inline void transfer_rescale(Complex *a, size_t n, double norm)
{
    for (size_t i = 0; i < n; ++i) {
        a[i].real /= norm;
        a[i].imag /= norm;
    }
}

/* out += (dagger_a ? A* : A) (dagger_b ? B* : B) */
static inline void transfer_mm(const Complex *a, const Complex *b, Complex *out,
                               size_t d, int dagger_a, int dagger_b)
{
    for (size_t i = 0; i < d; ++i) {
        for (size_t k = 0; k < d; ++k) {
            const Complex x = dagger_a ? transfer_conj(a[k*d+i]) : a[i*d+k];
            for (size_t j = 0; j < d; ++j) {
                const Complex y = dagger_b ? transfer_conj(b[j*d+k]) : b[k*d+j];
                out[i*d+j] = add(out[i*d+j], multiply(x, y));
            }
        }
    }
}

static double transfer_trace(const Complex *a, size_t d)
{
    double z = 0.0;
    for (size_t i = 0; i < d; ++i) z += a[i*d+i].real;
    return z;
}

static double transfer_sweep(const Complex *weights, Complex *grad, const uint64_t *x,
                             const uint64_t *y, size_t n, size_t nx, size_t ny,
                             size_t d, Complex *work)
{
    const size_t m = d*d, frame = 2*m+d, cell = ny*m;
    Complex *left = work, *next = work+frame;
    Complex *total = work + (grad ? n+2 : 2)*frame;
    Complex *tmp = total+m, *g = tmp+m;
    double loss = 0.0;
    left[0].real = left[2*m].real = 1.0;
    for (size_t t = 0; t < n; ++t) {
        const uint64_t in = x[t], out = y[t];
        if (in >= nx || out >= ny) return -1.0;
        const Complex *w = weights+(size_t)in*cell;
        memset(next, 0, frame*sizeof(Complex));
        for (size_t i = 0; i < m; ++i) total[i] = add(left[i], left[m+i]);
        /* Padding admits transitions from both sectors. A nonzero symbol
         * only propagates the active sector. */
        for (size_t a = 0; a < ny; ++a) {
            const Complex *op = w+a*m;
            memset(tmp, 0, m*sizeof(Complex));
            transfer_mm(a ? left : total, op, tmp, d, 0, 0);
            transfer_mm(op, tmp, next+(a ? 0 : m), d, 1, 0);
        }
        const double z = transfer_trace(next, d) + transfer_trace(next+m, d);
        if (!(z > 0.0) || !isfinite(z)) return NAN;
        transfer_rescale(next, 2*m, z);
        const Complex *path = w+(size_t)out*m;
        double scale = 0.0;
        for (size_t j = 0; j < d; ++j) {
            Complex v = {0.0, 0.0};
            for (size_t i = 0; i < d; ++i)
                v = add(v, multiply(left[2*m+i], path[i*d+j]));
            next[2*m+j] = v;
            scale += transfer_norm2(v);
        }
        if (!grad && scale == 0.0) return INFINITY;
        if (!(scale > 0.0) || !isfinite(scale)) return NAN;
        transfer_rescale(next+2*m, d, sqrt(scale));
        loss += log(z) - log(scale);
        Complex *old = left;
        left = next;
        next = grad ? left+frame : old;
    }
    const double mass = left[0].real + left[m].real;
    const double amp = hypot(left[2*m].real, left[2*m].imag);
    if (!(mass > 0.0) || !isfinite(mass)) return NAN;
    if (!grad && amp == 0.0) return INFINITY;
    if (!(amp > 0.0) || !isfinite(amp)) return NAN;
    loss += log(mass) - 2.0*log(amp);
    if (!isfinite(loss)) return NAN;
    if (!grad) return fmax(0.0, loss);

    /* The final forward frame can now hold the right boundary. Rescaling
     * either environment cancels in the local log-likelihood derivative. */
    Complex *right = left;
    memset(right, 0, frame*sizeof(Complex));
    right[0].real = right[m].real = right[2*m].real = 1.0;
    for (size_t t = n; t-- > 0;) {
        const uint64_t in = x[t], out = y[t];
        if (in >= nx || out >= ny) return -1.0;
        const Complex *w = weights+(size_t)in*cell;
        Complex *dst = grad+(size_t)in*cell;
        left = work+t*frame;
        memset(next, 0, frame*sizeof(Complex));
        memset(g, 0, cell*sizeof(Complex));
        for (size_t i = 0; i < m; ++i) total[i] = add(left[i], left[m+i]);
        double z = 0.0;
        for (size_t a = 0; a < ny; ++a) {
            const Complex *op = w+a*m;
            memset(tmp, 0, m*sizeof(Complex));
            transfer_mm(op, right+(a ? 0 : m), tmp, d, 0, 0);
            transfer_mm(a ? left : total, tmp, g+a*m, d, 0, 0);
            transfer_mm(tmp, op, next, d, 0, 1);
            if (!a) memcpy(next+m, next, m*sizeof(Complex));
            for (size_t i = 0; i < m; ++i)
                z += op[i].real*g[a*m+i].real + op[i].imag*g[a*m+i].imag;
        }
        const Complex *path = w+(size_t)out*m;
        Complex dot = {0.0, 0.0};
        double scale = 0.0;
        for (size_t i = 0; i < d; ++i) {
            Complex v = {0.0, 0.0};
            for (size_t j = 0; j < d; ++j)
                v = add(v, multiply(path[i*d+j], right[2*m+j]));
            next[2*m+i] = v;
            dot = add(dot, multiply(left[2*m+i], v));
            scale += transfer_norm2(v);
        }
        const double tr = transfer_trace(next, d), mag = hypot(dot.real, dot.imag);
        if (!(z > 0.0 && tr > 0.0 && mag > 0.0 && scale > 0.0) ||
            !(isfinite(z) && isfinite(tr) && isfinite(mag) && isfinite(scale))) return NAN;
        transfer_rescale(next, 2*m, tr);
        transfer_rescale(next+2*m, d, sqrt(scale));
        transfer_rescale(g, cell, z);
        const Complex reciprocal = {(dot.real/mag)/mag, (dot.imag/mag)/mag};
        for (size_t i = 0; i < d; ++i) {
            const Complex p = multiply(transfer_conj(left[2*m+i]), reciprocal);
            for (size_t j = 0; j < d; ++j) {
                const Complex v = multiply(p, transfer_conj(right[2*m+j]));
                const size_t k = (size_t)out*m+i*d+j;
                g[k].real -= v.real;
                g[k].imag -= v.imag;
            }
        }
        for (size_t i = 0; i < cell; ++i) {
            dst[i].real += 2.0*g[i].real;
            dst[i].imag += 2.0*g[i].imag;
        }
        Complex *old = right;
        right = next;
        next = old;
    }
    return fmax(0.0, loss);
}

/* For the joint event, the normalization is fixed by the weight state
 * and Bell bras. Only a ket and its adjoint are needed, with no sum over
 * output symbols or paired density environments. */
static double transfer_joint(const Complex *weights, Complex *grad, const uint64_t *x,
                             const uint64_t *y, size_t n, size_t nx, size_t ny,
                             size_t d, Complex *work, int channel)
{
    Complex *prefix = work, *next = work+d;
    const double normalization = channel ? (double)nx*(double)d : 1.0;
    double loss = (!channel && n) ? (double)(n-1)*log((double)d) : 0.0;
    prefix[0].real = 1.0;
    for (size_t t = 0; t < n; ++t) {
        const uint64_t in = x[t], out = y[t];
        if (in >= nx || out >= ny) return -1.0;
        const Complex *w = weights+((size_t)in*ny+(size_t)out)*d*d;
        double scale = 0.0;
        for (size_t j = 0; j < d; ++j) {
            Complex v = {0.0, 0.0};
            for (size_t i = 0; i < d; ++i)
                v = add(v, multiply(prefix[i], w[i*d+j]));
            next[j] = v;
            scale += transfer_norm2(v);
        }
        if (!grad && scale == 0.0) return INFINITY;
        if (!(scale > 0.0) || !isfinite(scale)) return NAN;
        loss -= log(scale*normalization);
        transfer_rescale(next, d, sqrt(scale));
        Complex *old = prefix;
        prefix = next;
        next = grad ? prefix+d : old;
    }
    /* A channel traces the final memory. The joint projection instead
     * selects the open zero boundary. */
    const double amp = channel ? 1.0 : hypot(prefix[0].real, prefix[0].imag);
    if (!grad && amp == 0.0) return INFINITY;
    if (!(amp > 0.0) || !isfinite(amp)) return NAN;
    loss -= 2.0 * log(amp);
    if (!isfinite(loss)) return NAN;
    if (!grad) return fmax(0.0, loss);
    Complex *suffix = prefix;
    if (channel) {
        for (size_t j = 0; j < d; ++j) suffix[j] = transfer_conj(prefix[j]);
    } else {
        memset(suffix, 0, d*sizeof(Complex));
        suffix[0].real = 1.0;
    }
    for (size_t t = n; t-- > 0;) {
        const uint64_t in = x[t], out = y[t];
        if (in >= nx || out >= ny) return -1.0;
        const size_t offset = ((size_t)in*ny+(size_t)out)*d*d;
        const Complex *w = weights+offset;
        Complex *dst = grad+offset;
        prefix = work+t*d;
        double scale = 0.0;
        Complex dot = {0.0, 0.0};
        for (size_t i = 0; i < d; ++i) {
            Complex v = {0.0, 0.0};
            for (size_t j = 0; j < d; ++j)
                v = add(v, multiply(w[i*d+j], suffix[j]));
            next[i] = v;
            scale += transfer_norm2(v);
            dot = add(dot, multiply(prefix[i], v));
        }
        const double mag = hypot(dot.real, dot.imag);
        if (!(mag > 0.0 && scale > 0.0 && isfinite(scale) && isfinite(mag))) return NAN;
        const Complex reciprocal = {(dot.real/mag)/mag, (dot.imag/mag)/mag};
        for (size_t i = 0; i < d; ++i) {
            const Complex p = multiply(transfer_conj(prefix[i]), reciprocal);
            for (size_t j = 0; j < d; ++j) {
                const Complex v = multiply(p, transfer_conj(suffix[j]));
                dst[i*d+j].real -= 2.0*v.real;
                dst[i*d+j].imag -= 2.0*v.imag;
            }
        }
        transfer_rescale(next, d, sqrt(scale));
        Complex *old = suffix;
        suffix = next;
        next = old;
    }
    return fmax(0.0, loss);
}

static PyObject *state_transfer_loss(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *wo, *xo, *yo, *go, *result = NULL;
    Py_buffer w = {0}, x = {0}, y = {0}, g = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    int joint = 0, channel = 0;
    if (!PyArg_ParseTuple(args, "OOOO|pp", &wo, &xo, &yo, &go, &joint, &channel)) return NULL;
    if (channel) joint = 1;
    if (PyObject_GetBuffer(wo, &w, flags) || PyObject_GetBuffer(xo, &x, flags) ||
        PyObject_GetBuffer(yo, &y, flags) ||
        (go != Py_None && PyObject_GetBuffer(go, &g, flags | PyBUF_WRITABLE))) goto done;
    if (!is_complex128(&w) || w.ndim != 4 || w.shape[0] < 1 || w.shape[1] < 1 ||
        w.shape[2] < 1 || w.shape[2] != w.shape[3] || !is_int64(&x) || !is_int64(&y) ||
        x.ndim != 1 || y.ndim != 1 || x.len != y.len ||
        ((uintptr_t)w.buf | (uintptr_t)x.buf | (uintptr_t)y.buf | (uintptr_t)g.buf) % 8u ||
        (g.obj && (!is_complex128(&g) || g.ndim != 4 ||
                   memcmp(w.shape, g.shape, 4*sizeof(Py_ssize_t)) ||
                   overlap(&g, &w) || overlap(&g, &x) || overlap(&g, &y)))) {
        PyErr_SetString(PyExc_ValueError, "Expected aligned complex128 (input, output, bond, bond) weights, equal int64 vectors and a distinct matching gradient.");
        goto done;
    }
    const size_t n = (size_t)x.shape[0], d = (size_t)w.shape[2];
    const size_t nx = (size_t)w.shape[0], ny = (size_t)w.shape[1];
    const size_t frames = g.obj ? n+2 : 2, width = joint ? d : 2*d*d+d;
    const size_t extra = joint ? 0 : (g.obj ? ny+2 : 2)*d*d;
    if (extra > SIZE_MAX/sizeof(Complex) || frames > (SIZE_MAX/sizeof(Complex) - extra)/width) {
        PyErr_NoMemory();
        goto done;
    }
    Complex *work = (Complex *)calloc(frames*width + extra, sizeof(Complex));
    if (!work) {
        PyErr_NoMemory();
        goto done;
    }
    double loss;
    Py_BEGIN_ALLOW_THREADS
    if (joint) {
        loss = transfer_joint((const Complex *)w.buf, (Complex *)g.buf,
                              (const uint64_t *)x.buf, (const uint64_t *)y.buf,
                              n, nx, ny, d, work, channel);
    } else {
        loss = transfer_sweep((const Complex *)w.buf, (Complex *)g.buf,
                              (const uint64_t *)x.buf, (const uint64_t *)y.buf,
                              n, nx, ny, d, work);
    }
    Py_END_ALLOW_THREADS
    free(work);
    if (loss < 0.0) PyErr_SetString(PyExc_ValueError, "Symbol outside the transfer state.");
    else result = PyFloat_FromDouble(loss);
done:
    if (g.obj) PyBuffer_Release(&g);
    if (y.obj) PyBuffer_Release(&y);
    if (x.obj) PyBuffer_Release(&x);
    if (w.obj) PyBuffer_Release(&w);
    return result;
}

/* For Hermitian effects, Re Tr(rho E) is the real dot product of the
 * interleaved buffers. No transposed stack or complex result is needed. */
static PyObject *born_readout(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *so, *eo, *po, *result = NULL;
    Py_buffer states = {0}, effects = {0}, probs = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOO", &so, &eo, &po)) return NULL;
    if (PyObject_GetBuffer(so, &states, flags) || PyObject_GetBuffer(eo, &effects, flags) ||
        PyObject_GetBuffer(po, &probs, flags | PyBUF_WRITABLE)) goto done;
    if (!is_complex128(&states) || !is_complex128(&effects) || !is_float64(&probs) ||
        states.ndim != 3 || effects.ndim != 3 || probs.ndim != 2 ||
        states.shape[0] < 1 || effects.shape[0] < 1 || states.shape[1] < 1 ||
        states.shape[1] != states.shape[2] || effects.shape[1] != states.shape[1] ||
        effects.shape[2] != states.shape[1] || probs.shape[0] != states.shape[0] ||
        probs.shape[1] != effects.shape[0] || overlap(&states, &probs) || overlap(&effects, &probs) ||
        ((uintptr_t)states.buf | (uintptr_t)effects.buf | (uintptr_t)probs.buf) % 8u) {
        PyErr_SetString(PyExc_ValueError, "Expected aligned complex128 batches of square states and effects and a distinct float64 output grid.");
        goto done;
    }
    const Py_ssize_t rows = states.shape[0], cols = effects.shape[0];
    const Py_ssize_t count = 2*states.shape[1]*states.shape[1];
#if OPENQML_CAN_AVX512_RUNTIME
    const int wide = count >= 8 && _openqml_has_avx512();
#endif
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < rows; ++i) {
        const double *a = (const double *)states.buf + i*count;
        for (Py_ssize_t j = 0; j < cols; ++j) {
            const double *b = (const double *)effects.buf + j*count;
            double dot = 0.0;
#if OPENQML_CAN_AVX512_RUNTIME
            if (wide) {
                dot = avx512_dot_f64(a, b, count);
            } else
#endif
            {
                for (Py_ssize_t t = 0; t < count; ++t) dot += a[t]*b[t];
            }
            ((double *)probs.buf)[i*cols+j] = dot;
        }
    }
    Py_END_ALLOW_THREADS
    Py_INCREF(Py_None);
    result = Py_None;
done:
    if (probs.obj) PyBuffer_Release(&probs);
    if (effects.obj) PyBuffer_Release(&effects);
    if (states.obj) PyBuffer_Release(&states);
    return result;
}
