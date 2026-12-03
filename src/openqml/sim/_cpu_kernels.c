#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    double real;
    double imag;
} Complex;

static inline Complex load_complex(const char *data, size_t index)
{
    Complex value;
    memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

static inline void store_complex(char *data, size_t index, Complex value)
{
    memcpy(data + index * sizeof(value), &value, sizeof(value));
}

static inline Complex multiply(Complex a, Complex b)
{
    Complex result = {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
    return result;
}

static inline Complex add(Complex a, Complex b)
{
    Complex result = {a.real + b.real, a.imag + b.imag};
    return result;
}

static void apply_gate(
    const char *state, char *output, size_t width, size_t rows, size_t first, size_t second,
    const Complex *matrix
)
{
    const size_t dimension = second ? 4 : 2;
    const size_t offsets[4] = {0, second ? second : first, first, first | second};
    const size_t low = second && second < first ? second : first;
    const size_t high = second > first ? second : first;
    const size_t interior = second ? high / 2 : low;
    int columns[4] = {-1, -1, -1, -1};
    int sparse = 1;
    for (size_t row = 0; row < dimension; row++) {
        for (size_t column = 0; column < dimension; column++) {
            Complex value = matrix[row * dimension + column];
            if (value.real == 0 && value.imag == 0) {
                continue;
            }
            if (columns[row] >= 0) {
                sparse = 0;
            }
            columns[row] = (int)column;
        }
        if (columns[row] < 0) {
            sparse = 0;
        }
    }
    for (size_t batch = 0; batch < rows; batch++) {
        for (size_t major = 0; major < width; major += 2 * high) {
            for (size_t middle = 0; middle < 2 * interior; middle += 2 * low) {
                size_t base = major + middle;
                if (sparse) {
                    for (size_t row = 0; row < dimension; row++) {
                        size_t column = (size_t)columns[row];
                        const char *source = state + (base + offsets[column]) * sizeof(Complex);
                        char *target = output + (base + offsets[row]) * sizeof(Complex);
                        Complex factor = matrix[row * dimension + column];
                        if (factor.real == 1 && factor.imag == 0) {
                            memcpy(target, source, low * sizeof(Complex));
                        } else {
                            for (size_t i = 0; i < low; i++) {
                                store_complex(target, i, multiply(factor, load_complex(source, i)));
                            }
                        }
                    }
                } else if (dimension == 2) {
                    for (size_t i = base; i < base + low; i++) {
                        Complex a = load_complex(state, i);
                        Complex b = load_complex(state, i + first);
                        store_complex(output, i, add(multiply(matrix[0], a), multiply(matrix[1], b)));
                        store_complex(
                            output, i + first, add(multiply(matrix[2], a), multiply(matrix[3], b))
                        );
                    }
                } else {
                    for (size_t i = base; i < base + low; i++) {
                        Complex a = load_complex(state, i);
                        Complex b = load_complex(state, i + offsets[1]);
                        Complex c = load_complex(state, i + offsets[2]);
                        Complex d = load_complex(state, i + offsets[3]);
                        for (size_t row = 0; row < 4; row++) {
                            const Complex *m = matrix + 4 * row;
                            Complex value = add(
                                add(multiply(m[0], a), multiply(m[1], b)),
                                add(multiply(m[2], c), multiply(m[3], d))
                            );
                            store_complex(output, i + offsets[row], value);
                        }
                    }
                }
            }
        }
        state += width * sizeof(Complex);
        output += width * sizeof(Complex);
    }
}

static int is_complex128(const Py_buffer *view)
{
    return view->format && strcmp(view->format, "Zd") == 0 && view->itemsize == sizeof(Complex);
}

static int power_of_two(Py_ssize_t value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

static int overlap(const Py_buffer *a, const Py_buffer *b)
{
    const uintptr_t x = (uintptr_t)a->buf;
    const uintptr_t y = (uintptr_t)b->buf;
    return x <= y ? y - x < (size_t)a->len : x - y < (size_t)b->len;
}

static int finite_buffer(const Py_buffer *view)
{
    const size_t count = (size_t)view->len / sizeof(Complex);
    for (size_t i = 0; i < count; i++) {
        Complex value = load_complex(view->buf, i);
        if (!isfinite(value.real) || !isfinite(value.imag)) {
            return 0;
        }
    }
    return 1;
}

static PyObject *apply(PyObject *self, PyObject *args)
{
    PyObject *state_object, *matrix_object, *output_object, *result = NULL;
    Py_ssize_t first, second;
    int trusted = 0, finite;
    Py_buffer state = {0}, matrix = {0}, output = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOOnn|p", &state_object, &matrix_object, &output_object,
                          &first, &second, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags) ||
        PyObject_GetBuffer(matrix_object, &matrix, flags) ||
        PyObject_GetBuffer(output_object, &output, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    Py_ssize_t dimension = second ? 4 : 2;
    if (!is_complex128(&state) || !is_complex128(&matrix) || !is_complex128(&output) ||
        state.ndim < 1 || state.len <= 0 || matrix.ndim < 2 ||
        matrix.shape[matrix.ndim - 2] != dimension || matrix.shape[matrix.ndim - 1] != dimension ||
        output.ndim != state.ndim || output.len != state.len ||
        overlap(&state, &output) || overlap(&matrix, &output)) {
        PyErr_SetString(PyExc_ValueError, "Expected separate contiguous complex128 gate buffers.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    for (int axis = 0; axis < state.ndim; axis++) {
        if (state.shape[axis] != output.shape[axis]) {
            PyErr_SetString(PyExc_ValueError, "Output shape must match the state buffer.");
            goto cleanup;
        }
    }
    if (!power_of_two(width) || width > state.len / (Py_ssize_t)sizeof(Complex) ||
        state.len % (width * (Py_ssize_t)sizeof(Complex)) != 0 ||
        !power_of_two(first) || first >= width ||
        (second && (!power_of_two(second) || second >= width || first == second))) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width or gate wire mask.");
        goto cleanup;
    }
    const size_t row_bytes = (size_t)width * sizeof(Complex);
    const size_t rows = (size_t)state.len / row_bytes;
    const size_t matrix_bytes = (size_t)dimension * (size_t)dimension * sizeof(Complex);
    const int batched = matrix.ndim > 2;
    int shape_matches = !batched || matrix.ndim == state.ndim + 1;
    for (int axis = 0; batched && shape_matches && axis < state.ndim - 1; axis++) {
        shape_matches = state.shape[axis] == matrix.shape[axis];
    }
    if (!shape_matches || (size_t)matrix.len % matrix_bytes != 0 ||
        (size_t)matrix.len / matrix_bytes != (batched ? rows : 1)) {
        PyErr_SetString(PyExc_ValueError, "Gate matrix batches must match the state rows.");
        goto cleanup;
    }
    Complex coefficients[16];
    Py_BEGIN_ALLOW_THREADS
    finite = trusted || (finite_buffer(&matrix) && finite_buffer(&state));
    if (finite && !batched) {
        memcpy(coefficients, matrix.buf, matrix_bytes);
        apply_gate(
            state.buf, output.buf, (size_t)width, rows, (size_t)first, (size_t)second, coefficients
        );
    } else if (finite) {
        for (size_t row = 0; row < rows; row++) {
            memcpy(coefficients, (const char *)matrix.buf + row * matrix_bytes, matrix_bytes);
            apply_gate(
                (const char *)state.buf + row * row_bytes, (char *)output.buf + row * row_bytes,
                (size_t)width, 1, (size_t)first, (size_t)second, coefficients
            );
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "Gate buffers must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (output.obj) {
        PyBuffer_Release(&output);
    }
    if (matrix.obj) {
        PyBuffer_Release(&matrix);
    }
    if (state.obj) {
        PyBuffer_Release(&state);
    }
    return result;
}

static PyMethodDef methods[] = {
    {"apply", apply, METH_VARARGS, "Apply a gate to finite buffers. The simulator supplies trusted inputs."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_cpu_kernels", NULL, -1, methods, NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__cpu_kernels(void)
{
    return PyModule_Create(&module);
}
