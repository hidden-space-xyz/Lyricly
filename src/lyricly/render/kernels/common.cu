typedef const float* Image;

struct Color {
    float r, g, b;
};

static __device__ __forceinline__ Color rgb(float r, float g, float b) { return {r, g, b}; }
static __device__ __forceinline__ Color load(Image c) { return {c[0], c[1], c[2]}; }
static __device__ __forceinline__ Color operator+(Color a, Color b) { return {a.r + b.r, a.g + b.g, a.b + b.b}; }
static __device__ __forceinline__ Color operator*(Color a, Color b) { return {a.r * b.r, a.g * b.g, a.b * b.b}; }
static __device__ __forceinline__ Color operator*(Color a, float b) { return {a.r * b, a.g * b, a.b * b}; }

static __device__ __forceinline__ float square(float x) { return x * x; }
static __device__ __forceinline__ float clamp(float x, float low, float high) { return fminf(fmaxf(x, low), high); }
static __device__ __forceinline__ float saturate(float x) { return clamp(x, 0.0f, 1.0f); }
static __device__ __forceinline__ float wrap(float x) { return x - floorf(x); }
static __device__ __forceinline__ float mix(float a, float b, float u) { return a + (b - a) * u; }
static __device__ __forceinline__ Color mix(Color a, Color b, float u) { return a + (b + a * -1.0f) * u; }

static __device__ __forceinline__ float smoothstep(float a, float b, float x) {
    float u = saturate((x - a) / (b - a));
    return u * u * (3 - 2 * u);
}

static __device__ __forceinline__ float bilinear(Image p, int row, int right, int down, float a, float b) {
    float top = p[0] * (1 - a) + p[right] * a;
    float bottom = p[down * row] * (1 - a) + p[down * row + right] * a;
    return top * (1 - b) + bottom * b;
}

static __device__ __forceinline__ float sample_tile(Image image, int n, float u, float v) {
    float x = wrap(u) * n, y = wrap(v) * n;
    int i = min((int)x, n - 1), j = min((int)y, n - 1);
    return bilinear(image + j * (n + 1) + i, n + 1, 1, 1, x - i, y - j);
}

static __device__ __forceinline__ float sample_noise(Image image, float u, float v) { return sample_tile(image, 1024, u, v); }

static __device__ __forceinline__ float sample_volume(Image volume, int n, float u, float v, float w) {
    float x = wrap(u) * n, y = wrap(v) * n, z = wrap(w) * n;
    int s = n + 1, i = min((int)x, n - 1), j = min((int)y, n - 1), k = min((int)z, n - 1);
    Image p = volume + (k * s + j) * s + i;
    return mix(bilinear(p, s, 1, 1, x - i, y - j), bilinear(p + s * s, s, 1, 1, x - i, y - j), z - k);
}

static __device__ __forceinline__ Color sample_image(Image image, int height, int width, float x, float y) {
    x = clamp(x - 0.5f, 0.0f, width - 1.0f);
    y = clamp(y - 0.5f, 0.0f, height - 1.0f);
    int i = (int)x, j = (int)y, right = i + 1 < width, down = j + 1 < height, size = height * width;
    Image p = image + j * width + i;
    float a = x - i, b = y - j;
    return {bilinear(p, width, right, down, a, b), bilinear(p + size, width, right, down, a, b), bilinear(p + 2 * size, width, right, down, a, b)};
}

static __device__ __forceinline__ void store(float* image, int size, int index, Color c) {
    image[index] = c.r;
    image[size + index] = c.g;
    image[2 * size + index] = c.b;
}

#define PIXEL(rows, columns) \
    int row = blockIdx.y * blockDim.y + threadIdx.y, column = blockIdx.x * blockDim.x + threadIdx.x; \
    if (row >= rows || column >= columns) return; \
    int size = rows * columns, index = row * columns + column;

static __device__ __forceinline__ Color pixel(Image image, int size, int index) { return {image[index], image[size + index], image[2 * size + index]}; }

static __device__ __forceinline__ float sample_plane(Image image, int height, int width, float x, float y) {
    x = clamp(x - 0.5f, 0.0f, width - 1.0f);
    y = clamp(y - 0.5f, 0.0f, height - 1.0f);
    int i = (int)x, j = (int)y;
    return bilinear(image + j * width + i, width, i + 1 < width, j + 1 < height, x - i, y - j);
}

static __device__ __forceinline__ float sample_ink(Image image, int height, int width, float x, float y) {
    x -= 0.5f;
    y -= 0.5f;
    if (!(x > -1 && y > -1 && x < width && y < height)) return 0;
    int i = (int)floorf(x), j = (int)floorf(y);
    float a = x - i, b = y - j, total = 0;
    for (int k = 0; k < 4; k++) {
        int u = i + (k & 1), v = j + (k >> 1);
        if (u >= 0 && v >= 0 && u < width && v < height) total += image[v * width + u] * (k & 1 ? a : 1 - a) * (k >> 1 ? b : 1 - b);
    }
    return total;
}

#define POINT(count) \
    int index = blockIdx.x * blockDim.x + threadIdx.x; \
    if (index >= count) return;

static __device__ __forceinline__ void splat(float* canvas, int rows, int columns, float x, float y, const float* weight, int channels) {
    x = x * DENSITY - 0.5f;
    y = y * DENSITY - 0.5f;
    if (!(x > -2 && y > -2 && x < columns + 1 && y < rows + 1)) return;
    int i = (int)floorf(x), j = (int)floorf(y);
    float a = x - i, b = y - j;
    for (int k = 0; k < 4; k++) {
        int u = i + (k & 1), v = j + (k >> 1);
        if (u < 0 || v < 0 || u >= columns || v >= rows) continue;
        float share = (k & 1 ? a : 1 - a) * (k >> 1 ? b : 1 - b) * DENSITY * DENSITY;
        for (int c = 0; c < channels; c++)
            if (weight[c] != 0) atomicAdd(canvas + (c * rows + v) * columns + u, weight[c] * share);
    }
}
