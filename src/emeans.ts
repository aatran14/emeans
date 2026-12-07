// e-means (arXiv 2611.09501): mini-batch k-means with EMA centroid updates and a cosine-annealed step.
// Batch size and peak step come from the paper's scaling laws. Every 5 batches, empty clusters
// are revived by splitting the biggest ones (simplified from the paper).
// Vectors are stored as f16; math is done in f32.

export type State = { S: Float32Array; N: Float32Array }
export type Vectors = Float16Array | Float32Array

export function hyperparameters(k: number, n: number) {
    const B = Math.min(n, 2 ** Math.round(Math.log2(0.035 * k ** 0.13 * n ** 0.88)))
    const alpha0 = Math.min(0.824 * k ** -0.46 * B ** 0.9 * n ** -0.45, 1)
    return { B, alpha0 }
}

export function startState(centroids: Float32Array, k: number, weight = 1e-10): State {
    return { S: centroids.map(v => v * weight), N: new Float32Array(k).fill(weight) }
}

export function centroidsOf({ S, N }: State, d: number): Float32Array {
    return S.map((v, i) => v / N[Math.floor(i / d)]!)
}

/** One pass over `data` in shuffled batches. `t` is the global batch number, `M` the total batch count. */
export function pass(state: State, data: Vectors, d: number, B: number, alpha0: number, t: number, M: number): number {
    const rows = data.length / d
    const order = [...Array(rows).keys()].sort(() => Math.random() - 0.5)
    const k = state.N.length
    const row = new Float32Array(d)
    for (let start = 0; start < rows; start += B) {
        const alpha = alpha0 * (0.1 + 0.9 * 0.5 * (1 + Math.cos((Math.PI * t++) / M)))
        const centroids = centroidsOf(state, d)
        const n = new Float32Array(k)
        const s = new Float32Array(k * d)
        for (const i of order.slice(start, start + B)) {
            row.set(data.subarray(i * d, i * d + d))
            const j = nearest(row, centroids, d)
            n[j]!++
            for (let x = 0; x < d; x++) s[j * d + x]! += row[x]!
        }
        for (let j = 0; j < k; j++) state.N[j] = (1 - alpha) * state.N[j]! + alpha * n[j]!
        for (let i = 0; i < k * d; i++) state.S[i] = (1 - alpha) * state.S[i]! + alpha * s[i]!
        if (t % 5 === 0) revive(state, d)
    }
    return t
}

function revive({ S, N }: State, d: number) {
    const mean = N.reduce((a, b) => a + b, 0) / N.length
    const dead = [...N.keys()].filter(j => N[j]! < 0.05 * mean)
    const donors = [...N.keys()].sort((a, b) => N[b]! - N[a]!)
    dead.forEach((j, r) => {
        const donor = donors[r % donors.length]!
        N[donor] = N[j] = N[donor]! / 2
        for (let x = 0; x < d; x++) {
            const nudge = 0.01 * (Math.random() - 0.5)
            S[donor * d + x] = S[donor * d + x]! / 2 + nudge * N[donor]!
            S[j * d + x] = S[donor * d + x]! - 2 * nudge * N[j]!
        }
    })
}

/** Index of the nearest centroid. `v` must be f32 and `d` a multiple of 4. */
export function nearest(v: Float32Array, centroids: Float32Array, d: number): number {
    let best = 0
    let bestDist = Infinity
    for (let j = 0, base = 0; base < centroids.length; j++, base += d) {
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0
        for (let x = 0; x < d; x += 4) {
            const e0 = v[x]! - centroids[base + x]!
            const e1 = v[x + 1]! - centroids[base + x + 1]!
            const e2 = v[x + 2]! - centroids[base + x + 2]!
            const e3 = v[x + 3]! - centroids[base + x + 3]!
            a0 += e0 * e0
            a1 += e1 * e1
            a2 += e2 * e2
            a3 += e3 * e3
        }
        const dist = a0 + a1 + a2 + a3
        if (dist < bestDist) {
            best = j
            bestDist = dist
        }
    }
    return best
}

export function distance(a: ArrayLike<number>, b: ArrayLike<number>): number {
    let sum = 0
    for (let x = 0; x < a.length; x++) sum += (a[x]! - b[x]!) ** 2
    return sum
}

export const toB64 = (v: Vectors) => Buffer.from(new Float16Array(v).buffer).toString("base64")
export const fromB64 = (s: string) => new Float32Array(new Float16Array(new Uint8Array(Buffer.from(s, "base64")).buffer))
export const f32ToB64 = (v: Float32Array) => Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString("base64")
export const f32FromB64 = (s: string) => new Float32Array(new Uint8Array(Buffer.from(s, "base64")).buffer)
export const toBytes = (v: Vectors) => new Uint8Array(new Float16Array(v).buffer)
export const fromBytes = (b: Uint8Array) => new Float16Array(new Uint8Array(b).buffer)
