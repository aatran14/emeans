import { Actor, type ActorContext, Compute, Ephemeral, Persisted } from "terse-sdk/actor"

import {
    centroidsOf,
    distance,
    f32FromB64,
    f32ToB64,
    fromB64,
    fromBytes,
    hyperparameters,
    nearest,
    pass,
    startState,
    toB64,
    toBytes
} from "./emeans.js"

type Entry = { seq: number; id: string; vec: string }
type Hit = { id: string; dist: number }
type SeqHit = { id: string; seq: number; dist: number }
type Config = { chunks: number; k: number; d: number; rows: number }
type Status = { step: string; walked: number; timings: string[]; sizes: number[]; actors: number }

// One cluster actor holds up to this many bytes of vectors; clusters fill an actor before the next one starts.
const ACTOR_BYTES = 128 * 1024 * 1024

export class Log extends Actor {
    @Persisted head = 0
    @Persisted cursor = 0
    @Persisted centroids = ""
    @Persisted d = 0
    @Persisted placement: number[] = []

    constructor(context: ActorContext) {
        super(context)
        this.db.exec("CREATE TABLE IF NOT EXISTS entries (seq INTEGER PRIMARY KEY, id TEXT, vec TEXT)")
    }

    async append(id: string, vec: string): Promise<number> {
        const seq = this.head + 1
        this.db.exec("INSERT INTO entries VALUES (?, ?, ?)", seq, id, vec)
        this.head = seq
        return seq
    }

    async readTail(): Promise<{ centroids: string; d: number; placement: number[]; entries: Entry[] }> {
        const entries = this.db.exec("SELECT seq, id, vec FROM entries WHERE seq > ?", this.cursor) as Entry[]
        return { centroids: this.centroids, d: this.d, placement: this.placement, entries }
    }

    /** placement[j] is the cluster actor that holds cluster j. */
    async setIndex(centroids: string, d: number, placement: number[]): Promise<void> {
        this.centroids = centroids
        this.d = d
        this.placement = placement
        this.cursor = this.head
    }

    async flush(): Promise<number> {
        const { entries } = await this.readTail()
        const cents = fromB64(this.centroids)
        for (const e of entries) {
            const j = nearest(fromB64(e.vec), cents, this.d)
            await Cluster.get(`a${this.placement[j]}`).add([j], [e.id], e.vec)
        }
        if (entries.length) this.cursor = entries.at(-1)!.seq
        return entries.length
    }
}

/** Holds whole clusters, up to about ACTOR_BYTES of vectors. */
export class Cluster extends Actor {
    constructor(context: ActorContext) {
        super(context)
        this.db.exec("CREATE TABLE IF NOT EXISTS vectors (cluster INTEGER, id TEXT, vec BLOB)")
        this.db.exec("CREATE INDEX IF NOT EXISTS by_cluster ON vectors (cluster)")
    }

    async clear(): Promise<void> {
        this.db.exec("DELETE FROM vectors")
    }

    async add(clusters: number[], ids: string[], vecs: string): Promise<void> {
        const all = fromB64(vecs)
        const d = all.length / ids.length
        await this.db.transaction(async () => {
            ids.forEach((id, i) =>
                this.db.exec("INSERT INTO vectors VALUES (?, ?, ?)", clusters[i]!, id, toBytes(all.subarray(i * d, i * d + d)))
            )
        })
    }

    async search(q: string, k: number, clusters: number[]): Promise<Hit[]> {
        const query = fromB64(q)
        const rows = this.db.exec(`SELECT id, vec FROM vectors WHERE cluster IN (${clusters.join(",")})`)
        return rows
            .map(r => ({ id: String(r.id), dist: distance(query, fromBytes(r.vec as Uint8Array)) }))
            .sort((a, b) => a.dist - b.dist)
            .slice(0, k)
    }
}

/** One slice of ~60k raw vectors (~120 MiB as f16), generated in place: bulk loads skip the log. */
@Compute({ memoryMiB: 512 })
export class Chunk extends Actor {
    @Persisted offset = 0
    @Persisted count = 0
    @Persisted d = 0
    @Ephemeral cache: Float16Array | null = null

    constructor(context: ActorContext) {
        super(context)
        this.db.exec("CREATE TABLE IF NOT EXISTS slices (part INTEGER PRIMARY KEY, vecs BLOB)")
    }

    /** Phase 0 + 1 in one call: generate this chunk's vectors, take the shared starts, run one e-means pass. */
    async create(offset: number, count: number, d: number, starts: string, k: number): Promise<void> {
        await this.generate(offset, count, d)
        await this.localPass(starts, k)
    }

    async generate(offset: number, count: number, d: number): Promise<void> {
        this.db.exec("DELETE FROM slices")
        this.cache = null
        for (let start = 0, part = 0; start < count; start += 6000, part++) {
            const rows = Math.min(6000, count - start)
            const vecs = new Float32Array(rows * d).map(() => Math.random() * 2 - 1)
            this.db.exec("INSERT INTO slices VALUES (?, ?)", part, toBytes(vecs))
        }
        this.offset = offset
        this.count = count
        this.d = d
    }

    /** Counts the vectors actually stored in this actor's database. */
    async check(): Promise<number> {
        const [row] = this.db.exec("SELECT COALESCE(SUM(LENGTH(vecs)), 0) AS bytes FROM slices")
        return this.d ? Number(row!.bytes) / (this.d * 2) : 0
    }

    async vector(i: number): Promise<string> {
        return toB64(this.#data().subarray(i * this.d, (i + 1) * this.d))
    }

    /** Phase 1: one e-means pass from the seed. Keeps the result until the coordinator pulls it. */
    async localPass(seed: string, k: number): Promise<void> {
        const state = startState(fromB64(seed), k)
        const { B, alpha0 } = hyperparameters(k, this.count)
        pass(state, this.#data(), this.d, B, alpha0, 0, Math.ceil(this.count / B))
        this.db.exec("CREATE TABLE IF NOT EXISTS candidate (S BLOB, N BLOB)")
        this.db.exec("DELETE FROM candidate")
        this.db.exec("INSERT INTO candidate VALUES (?, ?)", new Uint8Array(state.S.buffer), new Uint8Array(state.N.buffer))
    }

    async candidate(): Promise<{ S: string; N: string }> {
        const [row] = this.db.exec("SELECT S, N FROM candidate")
        const b64 = (b: unknown) => Buffer.from(b as Uint8Array).toString("base64")
        return { S: b64(row!.S), N: b64(row!.N) }
    }

    async walk(S: string, N: string, B: number, alpha0: number, t: number, M: number): Promise<{ S: string; N: string; t: number }> {
        const state = { S: f32FromB64(S), N: f32FromB64(N) }
        const next = pass(state, this.#data(), this.d, B, alpha0, t, M)
        return { S: f32ToB64(state.S), N: f32ToB64(state.N), t: next }
    }

    /** Phase 4a: label each vector with its nearest centroid. Returns how many vectors went to each cluster. */
    async label(centroids: string): Promise<number[]> {
        const data = this.#data()
        const cents = fromB64(centroids)
        const d = this.d
        const labels = new Uint16Array(this.count)
        const counts = new Array(cents.length / d).fill(0)
        const row = new Float32Array(d)
        for (let i = 0; i < this.count; i++) {
            row.set(data.subarray(i * d, i * d + d))
            labels[i] = nearest(row, cents, d)
            counts[labels[i]!]++
        }
        this.db.exec("CREATE TABLE IF NOT EXISTS labels (labels BLOB)")
        this.db.exec("DELETE FROM labels")
        this.db.exec("INSERT INTO labels VALUES (?)", new Uint8Array(labels.buffer))
        return counts
    }

    /** Phase 4b: send each vector to the cluster actor that holds its cluster. */
    async send(placement: number[]): Promise<void> {
        const data = this.#data()
        const d = this.d
        const [row] = this.db.exec("SELECT labels FROM labels")
        const labels = new Uint16Array(new Uint8Array(row!.labels as Uint8Array).buffer)
        const actors = Math.max(...placement) + 1
        const byActor = [...Array(actors)].map(() => [] as number[])
        labels.forEach((j, i) => byActor[placement[j]!]!.push(i))
        // Start at a different actor per chunk, so each cluster actor receives from about one chunk at a time.
        const start = (this.offset / this.count) % actors
        for (let n = 0; n < actors; n++) {
            const actor = (start + n) % actors
            const rows = byActor[actor]!
            if (rows.length === 0) continue
            const vecs = new Float16Array(rows.length * d)
            rows.forEach((i, r) => vecs.set(data.subarray(i * d, i * d + d), r * d))
            await Cluster.get(`a${actor}`).add(rows.map(i => labels[i]!), rows.map(i => `v${this.offset + i}`), toB64(vecs))
        }
    }

    #data(): Float16Array {
        if (this.cache) return this.cache
        // Read one slice at a time so only one extra slice (~12 MB) is in memory next to the cache.
        this.cache = new Float16Array(this.count * this.d)
        for (let part = 0, at = 0; at < this.cache.length; part++) {
            const [row] = this.db.exec("SELECT vecs FROM slices WHERE part = ?", part)
            const slice = fromBytes(row!.vecs as Uint8Array)
            this.cache.set(slice, at)
            at += slice.length
        }
        return this.cache
    }
}

/** Runs phases 2 to 4 one step per alarm. Phases 0 and 1 happen when each chunk is created. */
export class Coordinator extends Actor {
    @Persisted config: Config = { chunks: 0, k: 0, d: 0, rows: 0 }
    @Persisted step = "idle"
    @Persisted walked = 0
    @Persisted S = ""
    @Persisted N = ""
    @Persisted t = 0
    @Persisted timings: string[] = []
    @Persisted sizes: number[] = []
    @Persisted placement: number[] = []
    @Persisted stepStarted = 0

    async start(chunks: number, k: number, d: number, rows: number): Promise<void> {
        this.config = { chunks, k, d, rows }
        this.step = "merge"
        this.walked = 0
        this.timings = []
        this.sizes = []
        this.placement = []
        this.stepStarted = Date.now()
        this.alarm.set(Date.now())
    }

    async status(): Promise<Status> {
        const actors = this.placement.length ? Math.max(...this.placement) + 1 : 0
        return { step: this.step, walked: this.walked, timings: this.timings, sizes: this.sizes, actors }
    }

    async onAlarm(): Promise<void> {
        const step = this.step
        if (!["merge", "serial walk", "assign", "send"].includes(step)) return
        await this.#advance()
        this.timings = [...this.timings, `${step}: ${((Date.now() - this.stepStarted) / 1000).toFixed(1)} s`]
        this.stepStarted = Date.now()
        if (this.step !== "done") this.alarm.set(Date.now())
    }

    async #advance(): Promise<void> {
        const { chunks: count, k, d, rows } = this.config
        const chunks = [...Array(count).keys()].map(i => Chunk.get(`chunk${i}`))
        const { B, alpha0 } = hyperparameters(k, rows)
        const M = count * Math.ceil(rows / count / B)

        if (this.step === "merge") {
            // 2. merge: pull the candidate sets one at a time into f32 sums (count-weighted average)
            const S = new Float32Array(k * d)
            const N = new Float32Array(k)
            for (const c of chunks) {
                const r = await c.candidate()
                f32FromB64(r.S).forEach((v, i) => (S[i]! += v))
                f32FromB64(r.N).forEach((v, j) => (N[j]! += v))
            }
            this.S = f32ToB64(S)
            this.N = f32ToB64(N)
            this.t = 0
            this.step = "serial walk"
        } else if (this.step === "serial walk") {
            // 3. serial walk: one chunk per alarm, carrying the running sums forward
            const next = await chunks[this.walked]!.walk(this.S, this.N, B, alpha0, this.t, M)
            this.S = next.S
            this.N = next.N
            this.t = next.t
            this.walked++
            if (this.walked === count) this.step = "assign"
        } else if (this.step === "assign") {
            // 4a. label every vector with its nearest centroid; send the 5.5 MB centroids to 10 chunks at a time
            const centroids = toB64(centroidsOf({ S: f32FromB64(this.S), N: f32FromB64(this.N) }, d))
            const counts: number[][] = []
            for (let i = 0; i < count; i += 10) counts.push(...(await Promise.all(chunks.slice(i, i + 10).map(c => c.label(centroids)))))
            this.S = centroids
            // place clusters into actors: fill one actor to ACTOR_BYTES, then start the next
            this.sizes = [...Array(k).keys()].map(j => counts.reduce((sum, c) => sum + c[j]!, 0))
            let actor = 0
            let used = 0
            this.placement = this.sizes.map(size => {
                const bytes = size * d * 2
                if (used > 0 && used + bytes > ACTOR_BYTES) [actor, used] = [actor + 1, 0]
                used += bytes
                return actor
            })
            this.step = "send"
        } else if (this.step === "send") {
            // 4b. clear the cluster actors, send every vector to its cluster's actor, then point the log at the new index
            const actors = Math.max(...this.placement) + 1
            await Promise.all([...Array(actors).keys()].map(a => Cluster.get(`a${a}`).clear()))
            await Promise.all(chunks.map(c => c.send(this.placement)))
            await Log.get("main").setIndex(this.S, d, this.placement)
            this.step = "done"
        }
    }
}

/** Test: keeps writing 2 KB rows (one vector each) for `seconds`, overwriting so the table stays at 25k rows (50 MB). */
export class WriteTest extends Actor {
    constructor(context: ActorContext) {
        super(context)
        this.db.exec("CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY, vec BLOB)")
    }

    async write(seconds: number): Promise<{ seconds: number; rows: number }> {
        const started = Date.now()
        const vec = new Uint8Array(2048)
        let rows = 0
        while (Date.now() - started < seconds * 1000) this.db.exec("INSERT OR REPLACE INTO rows VALUES (?, ?)", rows++ % 25_000, vec)
        return { seconds: (Date.now() - started) / 1000, rows }
    }
}

/** Test: keeps reading 2 KB rows for `seconds`. `fill` loads 25k rows (50 MB) first, in one quick call. */
export class ReadTest extends Actor {
    constructor(context: ActorContext) {
        super(context)
        this.db.exec("CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY, vec BLOB)")
    }

    async fill(): Promise<number> {
        const vec = new Uint8Array(2048)
        await this.db.transaction(async () => {
            for (let i = 0; i < 25_000; i++) this.db.exec("INSERT OR REPLACE INTO rows VALUES (?, ?)", i, vec)
        })
        return 25_000
    }

    async read(seconds: number): Promise<{ seconds: number; rows: number }> {
        const started = Date.now()
        let rows = 0
        while (Date.now() - started < seconds * 1000) {
            this.db.exec("SELECT vec FROM rows WHERE id = ?", Math.floor(Math.random() * 25_000))
            rows++
        }
        return { seconds: (Date.now() - started) / 1000, rows }
    }
}

/** Test: waits on WriteTest for `seconds`, either inside a call or inside its own timer (like the Coordinator). */
export class WaitTest extends Actor {
    @Persisted results: string[] = []
    @Persisted pending: number[] = []

    async waitInCall(seconds: number): Promise<string> {
        const started = Date.now()
        await WriteTest.get("waited-on").write(seconds)
        return `waited ${((Date.now() - started) / 1000).toFixed(0)} s`
    }

    async waitInAlarm(seconds: number[]): Promise<void> {
        this.results = []
        this.pending = seconds
        this.alarm.set(Date.now())
    }

    async report(): Promise<string[]> {
        return this.results
    }

    async onAlarm(): Promise<void> {
        const [seconds, ...rest] = this.pending
        if (seconds === undefined) return
        this.pending = rest
        this.results = [...this.results, `timer ${seconds} s: started`]
        const started = Date.now()
        await WriteTest.get("waited-on-by-timer").write(seconds)
        this.results = [...this.results, `timer ${seconds} s: OK, waited ${((Date.now() - started) / 1000).toFixed(0)} s`]
        if (this.pending.length) this.alarm.set(Date.now())
    }
}

/** Test: does code keep running after Terse stops waiting? Counts seconds of busy work and saves each one. */
export class RunTest extends Actor {
    @Persisted count = 0
    @Persisted starts = 0
    @Persisted seconds = 0

    async startTimer(seconds: number): Promise<void> {
        this.count = 0
        this.starts = 0
        this.seconds = seconds
        this.alarm.set(Date.now())
    }

    async onAlarm(): Promise<void> {
        await this.#count(this.seconds)
    }

    async runCall(seconds: number): Promise<number> {
        this.count = 0
        this.starts = 0
        return this.#count(seconds)
    }

    async report(): Promise<{ count: number; starts: number }> {
        return { count: this.count, starts: this.starts }
    }

    async #count(seconds: number): Promise<number> {
        this.starts++
        for (let s = 0; s < seconds; s++) {
            const until = Date.now() + 1000
            let x = 0
            while (Date.now() < until) x += Math.sqrt(s + x)
            this.count++
        }
        return this.count
    }
}

/** Test: calls RunTest from another actor, so the call goes through the 30 s path. */
export class RunCaller extends Actor {
    async go(seconds: number): Promise<string> {
        try {
            return `returned ${await RunTest.get("call").runCall(seconds)}`
        } catch (error) {
            return `caller gave up: ${error instanceof Error ? error.message.slice(0, 80) : String(error)}`
        }
    }
}

/** Scans the vectors table 5,000 rows at a time by seq, keeping only the top k, so memory stays small. */
function scanTopK(db: { exec<R extends object>(sql: string, ...b: (string | number)[]): R[] }, where: string, query: Float32Array, k: number): SeqHit[] {
    let top: SeqHit[] = []
    for (let after = 0; ; ) {
        const rows = db.exec<{ seq: number; id: string; vec: Uint8Array }>(`SELECT seq, id, vec FROM vectors WHERE seq > ? ${where} ORDER BY seq LIMIT 5000`, after)
        if (rows.length === 0) return top
        for (const r of rows) top.push({ id: String(r.id), seq: Number(r.seq), dist: distance(query, fromBytes(r.vec)) })
        top = top.sort((a, b) => a.dist - b.dist).slice(0, k)
        after = Number(rows.at(-1)!.seq)
    }
}

// ---- Log with rollover (build plan block 1, projects/emeans.md) ----

/** Vectors per log actor. A full log is one chunk: 60k vectors, about 123 MB at 1,024 dims f16. */
export const LOG_CAPACITY = 60_000

/** Most vectors one write call may carry (about 2 MB of f16 at 1,024 dims). */
export const MAX_BATCH = 1_000

type WriteResult = { first: number; taken: number; next: number | null }

/**
 * The front door of one namespace. Actor ID is the namespace. Clients call only this actor:
 * it forwards each batch to the current log and moves to the next log when one fills.
 * Terse runs one call at a time per actor, so it is the only writer to its logs and every batch gets
 * one contiguous run of sequence numbers.
 */
export class Namespace extends Actor {
    @Persisted current = 0

    constructor(context: ActorContext) {
        super(context)
        // The newest seq of each ID. Search drops any copy that is not the newest.
        this.db.exec("CREATE TABLE IF NOT EXISTS ids (id TEXT PRIMARY KEY, seq INTEGER NOT NULL)")
    }

    /**
     * Saves vectors (base64 f16, d dims each, at most MAX_BATCH) under the client's IDs and acks with their sequence
     * numbers first..first+count-1. Writing an ID again (for example, retrying a write whose ack was lost) adds a newer
     * copy; search keeps only the newest copy of each ID.
     */
    async write(ids: string[], vecs: string, d: number): Promise<{ first: number; count: number }> {
        const size = d * 2
        const bytes = Buffer.from(vecs, "base64")
        if (!Number.isInteger(d) || d <= 0 || bytes.length % size !== 0) throw new Error(`payload is not a whole number of ${d}-dim f16 vectors`)
        const total = bytes.length / size
        if (ids.length !== total) throw new Error(`got ${ids.length} IDs for ${total} vectors`)
        let first = 0
        for (let at = 0; at < total; ) {
            const r = await LogActor.get(`${this.id}.${this.current}`).write(ids.slice(at), bytes.subarray(at * size).toString("base64"), d)
            if (at === 0) first = r.first
            await this.db.transaction(async () => {
                for (let i = 0; i < r.taken; i++) this.db.exec("INSERT OR REPLACE INTO ids VALUES (?, ?)", ids[at + i]!, r.first + i)
            })
            at += r.taken
            if (r.next !== null) this.current = r.next
        }
        return { first, count: total }
    }

    /** How many log actors this namespace has started. */
    async logs(): Promise<number> {
        return this.current + 1
    }

    /**
     * Top k by distance (squared L2) for query q (base64 f16). Searches the nearest `nprobe` clusters of the current
     * index plus every log not yet indexed, or with `exhaustive`, every cluster plus those logs: the true top k.
     * Only the newest copy of each ID counts.
     */
    async query(q: string, k: number, exhaustive = false, nprobe = 8): Promise<Hit[]> {
        const index = await CentroidActor.get(this.id).probe(q, exhaustive ? null : nprobe)
        const groups = new Map<number, number[]>()
        for (const j of index.clusters) groups.set(Math.floor(j / index.perActor), [...(groups.get(Math.floor(j / index.perActor)) ?? []), j])
        for (let fetch = k; ; fetch *= 2) {
            const parts = await Promise.all([
                ...[...groups].map(([a, clusters]) => ClusterActor.get(`${this.id}.b${index.build}.c${a}`).search(q, fetch, clusters)),
                ...[...Array(this.current + 1 - index.indexedLogs).keys()].map(i => LogActor.get(`${this.id}.${index.indexedLogs + i}`).search(q, fetch))
            ])
            const newest = parts
                .flat()
                .filter(h => Number(this.db.exec<{ seq: number }>("SELECT seq FROM ids WHERE id = ?", h.id)[0]?.seq) === h.seq)
                .sort((a, b) => a.dist - b.dist)
            // Done once k newest copies are in hand, or every part already returned all it has.
            if (newest.length >= k || parts.every(p => p.length < fetch)) return newest.slice(0, k).map(({ id, dist }) => ({ id, dist }))
        }
    }
}

/**
 * One log actor. Actor ID is `<namespace>.<n>`. Log n holds sequence numbers n*60k+1 to (n+1)*60k.
 * Once full it never changes again: it is a closed chunk.
 */
export class LogActor extends Actor {
    @Persisted count = 0
    @Persisted d = 0

    constructor(context: ActorContext) {
        super(context)
        this.db.exec("CREATE TABLE IF NOT EXISTS vectors (seq INTEGER PRIMARY KEY, id TEXT NOT NULL, vec BLOB NOT NULL)")
    }

    /**
     * Saves as many of `vecs` (base64 f16, d dims each) as fit, then acks.
     * `next` is set once this log is full: send the rest, and every later write, to log `next`.
     */
    async write(ids: string[], vecs: string, d: number): Promise<WriteResult> {
        const bytes = new Uint8Array(Buffer.from(vecs, "base64"))
        const size = d * 2
        if (!Number.isInteger(d) || d <= 0 || bytes.length % size !== 0) throw new Error(`payload is not a whole number of ${d}-dim f16 vectors`)
        if (this.d !== 0 && d !== this.d) throw new Error(`this log holds ${this.d}-dim vectors, got ${d}`)
        const rows = bytes.length / size
        if (ids.length !== rows) throw new Error(`got ${ids.length} IDs for ${rows} vectors`)
        if (rows > MAX_BATCH) throw new Error(`at most ${MAX_BATCH} vectors per write, got ${rows}`)

        const { base, n } = this.#where()
        const first = base + this.count + 1
        const taken = Math.min(rows, LOG_CAPACITY - this.count)
        if (taken > 0) {
            await this.db.transaction(async () => {
                for (let i = 0; i < taken; i++) this.db.exec("INSERT INTO vectors VALUES (?, ?, ?)", first + i, ids[i]!, bytes.subarray(i * size, (i + 1) * size))
                this.count += taken
                this.d = d
            })
        }
        if (this.count < LOG_CAPACITY) return { first, taken, next: null }
        return { first, taken, next: n + 1 }
    }

    /** Reads up to MAX_BATCH vectors starting at sequence number `from`, as base64 f16. */
    async read(from: number, count: number): Promise<{ seqs: number[]; ids: string[]; vecs: string }> {
        const rows = this.db.exec<{ seq: number; id: string; vec: Uint8Array }>(
            "SELECT seq, id, vec FROM vectors WHERE seq >= ? ORDER BY seq LIMIT ?",
            from,
            Math.min(count, MAX_BATCH)
        )
        return { seqs: rows.map(r => Number(r.seq)), ids: rows.map(r => String(r.id)), vecs: Buffer.concat(rows.map(r => Buffer.from(r.vec))).toString("base64") }
    }

    /** Every vector in this log, nearest first, top k. Used for logs the index does not cover yet. */
    async search(q: string, k: number): Promise<SeqHit[]> {
        const query = fromB64(q)
        return scanTopK(this.db, "", query, k)
    }

    async dims(): Promise<{ count: number; d: number }> {
        return { count: this.count, d: this.d }
    }

    /** Reads the vectors at the given sequence numbers, in that order, as base64 f16. */
    async pick(seqs: number[]): Promise<string> {
        return Buffer.concat(
            seqs.map(seq => {
                const [row] = this.db.exec<{ vec: Uint8Array }>("SELECT vec FROM vectors WHERE seq = ?", seq)
                if (!row) throw new Error(`no vector at seq ${seq}`)
                return Buffer.from(row.vec)
            })
        ).toString("base64")
    }

    async stats(): Promise<{ count: number; full: boolean; firstSeq: number | null; lastSeq: number | null }> {
        const [row] = this.db.exec<{ lo: number | null; hi: number | null }>("SELECT MIN(seq) AS lo, MAX(seq) AS hi FROM vectors")
        return { count: this.count, full: this.count >= LOG_CAPACITY, firstSeq: row?.lo ?? null, lastSeq: row?.hi ?? null }
    }

    #where(): { namespace: string; n: number; base: number } {
        const dot = this.id.lastIndexOf(".")
        const n = Number(this.id.slice(dot + 1))
        if (dot <= 0 || !Number.isInteger(n) || n < 0) throw new Error(`log actor ID must be <namespace>.<n>, got ${this.id}`)
        return { namespace: this.id.slice(0, dot), n, base: n * LOG_CAPACITY }
    }
}

// ---- Coordinator, job queue and stateless workers (build plan blocks 2 and 3, projects/emeans.md) ----

type Job = { id: number; kind: string; log: number; input: string }
type JobRow = { id: number; kind: string; log: number; state: string; worker: string | null; attempts: number; result: string | null }
type BuildStatus = { build: number; step: string; logs: number; k: number; walked: number }

/** A job that keeps failing is given up after this many tries. */
const MAX_ATTEMPTS = 3

/**
 * The Coordinator for one namespace. Actor ID is the namespace. Holds the durable job list and keeps the build steps
 * in order: pass (every closed log at once), walk (one log after another), send (every log at once), switch.
 * Jobs only run on closed logs, which never change, so running a job twice gives a valid result either time.
 * Workers pull jobs with `take` and report with `done`. A job with no report by its deadline is handed out again.
 * The queue only ever calls brand-new worker IDs, so it never waits on a busy worker.
 */
export class JobQueue extends Actor {
    @Persisted workers = 0
    @Persisted deadlineMs = 300_000
    @Persisted build = 0
    @Persisted step = "idle"
    @Persisted logs = 0
    @Persisted k = 0
    @Persisted d = 0
    @Persisted walked = 0
    @Persisted t = 0
    @Persisted parallel = 1

    constructor(context: ActorContext) {
        super(context)
        this.db.exec(
            "CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, log INTEGER NOT NULL, state TEXT NOT NULL, worker TEXT, deadline INTEGER, attempts INTEGER NOT NULL DEFAULT 0, result TEXT)"
        )
        // Build state too big for fields: starts, the running sums S and N, the final centroids.
        this.db.exec("CREATE TABLE IF NOT EXISTS blobs (name TEXT PRIMARY KEY, value BLOB)")
    }

    /** Adds one job per log, all or none, and starts `workers` fresh workers. Refuses logs that are not closed. */
    async add(kind: string, logs: number[], workers: number, deadlineMs?: number): Promise<number[]> {
        if (!(kind in JOBS)) throw new Error(`unknown job kind ${kind}`)
        for (const n of logs) {
            const s = await LogActor.get(`${this.id}.${n}`).stats()
            if (!s.full) throw new Error(`log ${n} is not closed (${s.count} of ${LOG_CAPACITY} vectors)`)
        }
        if (deadlineMs !== undefined) this.deadlineMs = deadlineMs
        const ids = logs.map(n => this.#enqueue(kind, n))
        for (let i = 0; i < Math.min(workers, logs.length); i++) await this.#startWorker()
        return ids
    }

    /**
     * Builds a new index over every closed log. k defaults to the square root of the vector count.
     * The read path keeps using the previous index until the new one is complete, then switches in one step.
     */
    async startBuild(workers: number, k?: number): Promise<BuildStatus> {
        if (!["idle", "done", "failed"].includes(this.step)) throw new Error(`a build is already running (step ${this.step})`)
        const logs = (await Namespace.get(this.id).logs()) - 1 // every log but the current one is closed
        if (logs < 1) throw new Error("no closed logs to build from")
        const n = logs * LOG_CAPACITY
        k ??= Math.round(Math.sqrt(n))
        // Shared starting centroids: k distinct random vectors from the closed logs.
        const seqs = new Set<number>()
        while (seqs.size < k) seqs.add(1 + Math.floor(Math.random() * n))
        const byLog = new Map<number, number[]>()
        for (const seq of seqs) byLog.set(Math.floor((seq - 1) / LOG_CAPACITY), [...(byLog.get(Math.floor((seq - 1) / LOG_CAPACITY)) ?? []), seq])
        const parts: Buffer[] = []
        for (const [log, list] of byLog) parts.push(Buffer.from(await LogActor.get(`${this.id}.${log}`).pick(list), "base64"))
        const starts = Buffer.concat(parts)
        const d = starts.length / 2 / k

        // Jobs left over from an earlier build must not feed this one.
        this.db.exec("UPDATE jobs SET state = 'failed' WHERE kind != 'check' AND state IN ('pending', 'running')")
        this.build = this.build + 1
        this.logs = logs
        this.k = k
        this.d = d
        this.walked = 0
        this.t = 0
        this.parallel = workers
        this.#setBlob("starts", starts)
        this.#setBlob("S", Buffer.from(new Float32Array(k * d).buffer))
        this.#setBlob("N", Buffer.from(new Float32Array(k).buffer))
        this.step = "pass"
        for (let log = 0; log < logs; log++) this.#enqueue("pass", log)
        for (let i = 0; i < Math.min(workers, logs); i++) await this.#startWorker()
        return this.buildStatus()
    }

    async buildStatus(): Promise<BuildStatus> {
        return { build: this.build, step: this.step, logs: this.logs, k: this.k, walked: this.walked }
    }

    /** Hands the worker the oldest pending job, or a running job past its deadline, with its input. Null when there is nothing to do. */
    async take(worker: string): Promise<Job | null> {
        const now = Date.now()
        while (true) {
            const [job] = this.db.exec<JobRow>(
                "SELECT * FROM jobs WHERE state = 'pending' OR (state = 'running' AND deadline < ?) ORDER BY id LIMIT 1",
                now
            )
            if (!job) return null
            if (job.attempts >= MAX_ATTEMPTS) {
                this.db.exec("UPDATE jobs SET state = 'failed' WHERE id = ?", job.id)
                if (job.kind !== "check") this.step = "failed"
                continue
            }
            this.db.exec("UPDATE jobs SET state = 'running', worker = ?, deadline = ?, attempts = attempts + 1 WHERE id = ?", worker, now + this.deadlineMs, job.id)
            this.#armAlarm()
            return { id: Number(job.id), kind: String(job.kind), log: Number(job.log), input: this.#input(String(job.kind)) }
        }
    }

    /** Records a result and moves the build on. The first report for a job wins; a late report is ignored. */
    async done(id: number, worker: string, result: string): Promise<boolean> {
        const [job] = this.db.exec<JobRow>("SELECT * FROM jobs WHERE id = ?", id)
        if (!job || job.state === "done" || job.state === "failed") return false
        // Only check results are kept; build results are folded into the build state right here.
        this.db.exec("UPDATE jobs SET state = 'done', worker = ?, result = ? WHERE id = ?", worker, job.kind === "check" ? result : null, id)
        if (job.kind === "pass") this.#mergePass(result)
        if (job.kind === "walk") await this.#nextWalk(result)
        if (job.kind === "send") await this.#maybeSwitch()
        return true
    }

    /** A worker hit an error: put the job back so it is tried again, up to MAX_ATTEMPTS. */
    async release(id: number, worker: string): Promise<void> {
        this.db.exec("UPDATE jobs SET state = 'pending', deadline = NULL WHERE id = ? AND state = 'running' AND worker = ?", id, worker)
    }

    async status(): Promise<JobRow[]> {
        return this.db.exec<JobRow>("SELECT id, kind, log, state, worker, attempts, result FROM jobs ORDER BY id").map(r => ({
            ...r,
            id: Number(r.id),
            log: Number(r.log),
            attempts: Number(r.attempts)
        }))
    }

    /** At the earliest deadline: if a job's worker went silent, start a fresh worker to pick it up. */
    async onAlarm(): Promise<void> {
        const [expired] = this.db.exec("SELECT id FROM jobs WHERE state = 'running' AND deadline < ? LIMIT 1", Date.now())
        if (expired) await this.#startWorker()
        this.#armAlarm()
    }

    /** Each pass result is added into the running sums (a count-weighted average once divided). Last one starts the walk. */
    #mergePass(result: string): void {
        const r = JSON.parse(result) as { S: string; N: string }
        const S = new Float32Array(new Uint8Array(this.#blob("S")).buffer)
        const N = new Float32Array(new Uint8Array(this.#blob("N")).buffer)
        f32FromB64(r.S).forEach((v, i) => (S[i]! += v))
        f32FromB64(r.N).forEach((v, j) => (N[j]! += v))
        this.#setBlob("S", Buffer.from(S.buffer))
        this.#setBlob("N", Buffer.from(N.buffer))
        if (this.#open("pass") === 0) {
            this.step = "walk"
            this.#enqueue("walk", 0)
        }
    }

    /** The walk carries S and N through one log after another. After the last log, the centroids are final: send. */
    async #nextWalk(result: string): Promise<void> {
        const r = JSON.parse(result) as { S: string; N: string; t: number }
        this.#setBlob("S", Buffer.from(f32FromB64(r.S).buffer))
        this.#setBlob("N", Buffer.from(f32FromB64(r.N).buffer))
        this.t = r.t
        this.walked = this.walked + 1
        if (this.walked < this.logs) return void this.#enqueue("walk", this.walked)
        const state = { S: new Float32Array(new Uint8Array(this.#blob("S")).buffer), N: new Float32Array(new Uint8Array(this.#blob("N")).buffer) }
        this.#setBlob("centroids", Buffer.from(new Float16Array(centroidsOf(state, this.d)).buffer))
        this.step = "send"
        for (let log = 0; log < this.logs; log++) this.#enqueue("send", log)
        // The worker that reported keeps going; start the rest so sends run side by side.
        for (let i = 1; i < Math.min(this.parallel, this.logs); i++) await this.#startWorker()
    }

    /** When every vector has reached its cluster actor, point the read path at the new index in one call. */
    async #maybeSwitch(): Promise<void> {
        if (this.#open("send") > 0) return
        await CentroidActor.get(this.id).set(this.build, this.#blob("centroids").toString("base64"), this.d, this.#perActor(), this.logs)
        this.step = "done"
    }

    #input(kind: string): string {
        const n = this.logs * LOG_CAPACITY
        if (kind === "pass") {
            const { B, alpha0 } = hyperparameters(this.k, LOG_CAPACITY)
            return JSON.stringify({ starts: this.#blob("starts").toString("base64"), k: this.k, d: this.d, B, alpha0, M: Math.ceil(LOG_CAPACITY / B) })
        }
        if (kind === "walk") {
            const { B, alpha0 } = hyperparameters(this.k, n)
            const S = this.#blob("S").toString("base64")
            const N = this.#blob("N").toString("base64")
            return JSON.stringify({ S, N, t: this.t, d: this.d, B, alpha0, M: this.logs * Math.ceil(LOG_CAPACITY / B) })
        }
        if (kind === "send") return JSON.stringify({ centroids: this.#blob("centroids").toString("base64"), d: this.d, build: this.build, perActor: this.#perActor() })
        return "{}"
    }

    /** Whole clusters per cluster actor, so an average actor holds about ACTOR_BYTES. */
    #perActor(): number {
        const averageBytes = ((this.logs * LOG_CAPACITY) / this.k) * this.d * 2
        return Math.max(1, Math.floor(ACTOR_BYTES / averageBytes))
    }

    #open(kind: string): number {
        return Number(this.db.exec<{ n: number }>("SELECT COUNT(*) AS n FROM jobs WHERE kind = ? AND state IN ('pending', 'running')", kind)[0]!.n)
    }

    #enqueue(kind: string, log: number): number {
        this.db.exec("INSERT INTO jobs (kind, log, state) VALUES (?, ?, 'pending')", kind, log)
        return Number(this.db.exec<{ id: number }>("SELECT last_insert_rowid() AS id")[0]!.id)
    }

    #blob(name: string): Buffer {
        const [row] = this.db.exec<{ value: Uint8Array }>("SELECT value FROM blobs WHERE name = ?", name)
        return Buffer.from(row!.value)
    }

    #setBlob(name: string, value: Buffer): void {
        this.db.exec("INSERT OR REPLACE INTO blobs VALUES (?, ?)", name, new Uint8Array(value))
    }

    #armAlarm(): void {
        const [row] = this.db.exec<{ next: number | null }>("SELECT MIN(deadline) AS next FROM jobs WHERE state = 'running'")
        if (row?.next != null) this.alarm.set(Number(row.next) + 1)
    }

    async #startWorker(): Promise<void> {
        const id = `${this.id}.w${this.workers}`
        this.workers = this.workers + 1
        await Worker.get(id).wake(this.id)
    }
}

/** Reads a whole closed log into memory: seqs, ids and the vectors as f16. */
async function loadLog(namespace: string, n: number): Promise<{ seqs: number[]; ids: string[]; vecs: Float16Array; d: number }> {
    const log = LogActor.get(`${namespace}.${n}`)
    const { count, d } = await LogActor.get(`${namespace}.${n}`).dims()
    // One copy of the log in memory: each batch is copied straight into place.
    const vecs = new Float16Array(count * d)
    const seqs: number[] = []
    const ids: string[] = []
    for (let from = n * LOG_CAPACITY + 1; ; ) {
        const r = await log.read(from, MAX_BATCH)
        if (r.seqs.length === 0) break
        const b = Buffer.from(r.vecs, "base64")
        vecs.set(new Float16Array(b.buffer, b.byteOffset, b.byteLength / 2), seqs.length * d)
        seqs.push(...r.seqs)
        ids.push(...r.ids)
        from = r.seqs.at(-1)! + 1
    }
    return { seqs, ids, vecs, d }
}

/** What each job kind does with one closed log, given its input. Returns its result as JSON. */
const JOBS: Record<string, (namespace: string, log: number, input: string) => Promise<string>> = {
    /** Reads every vector of the log: count, seq range, and a byte sum to check against what was written. */
    async check(namespace, n) {
        const log = LogActor.get(`${namespace}.${n}`)
        let count = 0
        let sum = 0
        let firstSeq: number | null = null
        let lastSeq: number | null = null
        for (let from = n * LOG_CAPACITY + 1; ; ) {
            const r = await log.read(from, MAX_BATCH)
            if (r.seqs.length === 0) break
            for (const b of Buffer.from(r.vecs, "base64")) sum = (sum + b) >>> 0
            count += r.seqs.length
            firstSeq ??= r.seqs[0]!
            lastSeq = r.seqs.at(-1)!
            from = lastSeq + 1
        }
        return JSON.stringify({ count, sum, firstSeq, lastSeq })
    },

    /** One e-means pass over this log from the shared starts. */
    async pass(namespace, n, input) {
        const p = JSON.parse(input) as { starts: string; k: number; d: number; B: number; alpha0: number; M: number }
        const { vecs } = await loadLog(namespace, n)
        const state = startState(fromB64(p.starts), p.k)
        pass(state, vecs, p.d, p.B, p.alpha0, 0, p.M)
        return JSON.stringify({ S: f32ToB64(state.S), N: f32ToB64(state.N) })
    },

    /** One step of the serial walk: carry the running state through this log. */
    async walk(namespace, n, input) {
        const p = JSON.parse(input) as { S: string; N: string; t: number; d: number; B: number; alpha0: number; M: number }
        const { vecs } = await loadLog(namespace, n)
        const state = { S: f32FromB64(p.S), N: f32FromB64(p.N) }
        const t = pass(state, vecs, p.d, p.B, p.alpha0, p.t, p.M)
        return JSON.stringify({ S: f32ToB64(state.S), N: f32ToB64(state.N), t })
    },

    /** Label each vector with its nearest centroid and send it to the cluster actor holding that cluster. */
    async send(namespace, n, input) {
        const p = JSON.parse(input) as { centroids: string; d: number; build: number; perActor: number }
        const { seqs, ids, vecs } = await loadLog(namespace, n)
        const cents = fromB64(p.centroids)
        const d = p.d
        const row = new Float32Array(d)
        // Group this log's vectors by cluster.
        const members = new Map<number, number[]>()
        for (let i = 0; i < seqs.length; i++) {
            row.set(vecs.subarray(i * d, i * d + d))
            const j = nearest(row, cents, d)
            let list = members.get(j)
            if (!list) members.set(j, (list = []))
            list.push(i)
        }
        // One call per cluster actor per ~MAX_BATCH vectors, each carrying whole clusters.
        const byActor = new Map<number, number[]>()
        for (const j of members.keys()) {
            const a = Math.floor(j / p.perActor)
            let list = byActor.get(a)
            if (!list) byActor.set(a, (list = []))
            list.push(j)
        }
        for (const [a, clusters] of byActor) {
            const actor = ClusterActor.get(`${namespace}.b${p.build}.c${a}`)
            let batch: { cluster: number; seqs: number[]; ids: string[]; vecs: string }[] = []
            let size = 0
            const flush = async () => {
                if (batch.length) await actor.add(n, batch)
                batch = []
                size = 0
            }
            for (const j of clusters) {
                const rows = members.get(j)!
                const out = new Float16Array(rows.length * d)
                rows.forEach((i, r) => out.set(vecs.subarray(i * d, i * d + d), r * d))
                batch.push({ cluster: j, seqs: rows.map(i => seqs[i]!), ids: rows.map(i => ids[i]!), vecs: toB64(out) })
                size += rows.length
                if (size >= MAX_BATCH) await flush()
            }
            await flush()
        }
        return JSON.stringify({ sent: seqs.length })
    }
}

/**
 * A stateless worker. Woken by a queue, it runs one job per alarm on its own timer, reports, and goes again until
 * the queue is empty. It keeps no data between jobs; any worker can take any job.
 */
@Compute({ memoryMiB: 512 })
export class Worker extends Actor {
    @Persisted queue = ""

    async wake(queue: string): Promise<void> {
        this.queue = queue
        this.alarm.set(Date.now())
    }

    async onAlarm(): Promise<void> {
        const queue = JobQueue.get(this.queue)
        const job = await queue.take(this.id)
        if (!job) return
        try {
            await queue.done(job.id, this.id, await JOBS[job.kind]!(this.queue, job.log, job.input))
        } catch {
            await queue.release(job.id, this.id).catch(() => undefined)
        }
        this.alarm.set(Date.now())
    }
}

/** The read path's entry: the current index's centroids and where each cluster lives. Actor ID is the namespace. */
export class CentroidActor extends Actor {
    @Persisted build = 0
    @Persisted d = 0
    @Persisted perActor = 1
    @Persisted indexedLogs = 0
    @Ephemeral cache: { build: number; cents: Float32Array } | null = null

    constructor(context: ActorContext) {
        super(context)
        this.db.exec("CREATE TABLE IF NOT EXISTS centroids (build INTEGER PRIMARY KEY, value BLOB)")
    }

    /** Switches to a new index in one step. Older or repeated builds are ignored. */
    async set(build: number, centroids: string, d: number, perActor: number, indexedLogs: number): Promise<void> {
        if (build <= this.build) return
        await this.db.transaction(async () => {
            this.db.exec("DELETE FROM centroids")
            this.db.exec("INSERT INTO centroids VALUES (?, ?)", build, new Uint8Array(Buffer.from(centroids, "base64")))
            this.build = build
            this.d = d
            this.perActor = perActor
            this.indexedLogs = indexedLogs
        })
    }

    /** The nearest `nprobe` clusters to q, or every cluster when nprobe is null. Before any build: no clusters, no logs indexed. */
    async probe(q: string, nprobe: number | null): Promise<{ build: number; perActor: number; indexedLogs: number; clusters: number[] }> {
        if (this.cache?.build !== this.build) {
            const [row] = this.db.exec<{ value: Uint8Array }>("SELECT value FROM centroids WHERE build = ?", this.build)
            this.cache = row ? { build: this.build, cents: new Float32Array(fromBytes(row.value)) } : null
        }
        if (!this.cache) return { build: 0, perActor: 1, indexedLogs: 0, clusters: [] }
        const cents = this.cache.cents
        const k = cents.length / this.d
        const query = fromB64(q)
        const all = [...Array(k).keys()]
        const clusters =
            nprobe === null
                ? all
                : all
                      .map(j => ({ j, dist: distance(query, cents.subarray(j * this.d, (j + 1) * this.d)) }))
                      .sort((a, b) => a.dist - b.dist)
                      .slice(0, nprobe)
                      .map(p => p.j)
        return { build: this.build, perActor: this.perActor, indexedLogs: this.indexedLogs, clusters }
    }

    /** Cluster j of build b lives in cluster actor `<namespace>.b<b>.c<floor(j / perActor)>`. */
    async get(): Promise<{ build: number; centroids: string; d: number; perActor: number; indexedLogs: number }> {
        const [row] = this.db.exec<{ value: Uint8Array }>("SELECT value FROM centroids WHERE build = ?", this.build)
        return { build: this.build, centroids: row ? Buffer.from(row.value).toString("base64") : "", d: this.d, perActor: this.perActor, indexedLogs: this.indexedLogs }
    }
}

/** Holds whole clusters of one build, up to about ACTOR_BYTES. Actor ID is `<namespace>.b<build>.c<a>`. */
export class ClusterActor extends Actor {
    constructor(context: ActorContext) {
        super(context)
        // One row per cluster per log: each cluster is read as a few big sequential blobs.
        this.db.exec(
            "CREATE TABLE IF NOT EXISTS parts (cluster INTEGER NOT NULL, log INTEGER NOT NULL, seqs BLOB NOT NULL, ids TEXT NOT NULL, vecs BLOB NOT NULL, PRIMARY KEY (cluster, log))"
        )
    }

    /** Keyed by (cluster, log), so a send job that runs twice writes the same rows again. */
    async add(log: number, parts: { cluster: number; seqs: number[]; ids: string[]; vecs: string }[]): Promise<void> {
        await this.db.transaction(async () => {
            for (const p of parts)
                this.db.exec(
                    "INSERT OR REPLACE INTO parts VALUES (?, ?, ?, ?, ?)",
                    p.cluster,
                    log,
                    new Uint8Array(new Uint32Array(p.seqs).buffer),
                    JSON.stringify(p.ids),
                    new Uint8Array(Buffer.from(p.vecs, "base64"))
                )
        })
    }

    /** The vectors in the given clusters, nearest first, top k. Reads one cluster at a time. */
    async search(q: string, k: number, clusters: number[]): Promise<SeqHit[]> {
        const query = fromB64(q)
        const d = query.length
        // Running top k, nearest first. Only vectors that beat the current k-th get an ID lookup.
        const top: SeqHit[] = []
        let worst = Infinity
        for (const j of clusters) {
            for (const r of this.db.exec<{ seqs: Uint8Array; ids: string; vecs: Uint8Array }>("SELECT seqs, ids, vecs FROM parts WHERE cluster = ?", j)) {
                const seqs = new Uint32Array(new Uint8Array(r.seqs).buffer)
                const vecs = new Float32Array(fromBytes(r.vecs))
                let ids: string[] | null = null
                for (let i = 0, base = 0; i < seqs.length; i++, base += d) {
                    let sum = 0
                    for (let x = 0; x < d; x++) {
                        const e = query[x]! - vecs[base + x]!
                        sum += e * e
                    }
                    if (sum >= worst) continue
                    ids ??= JSON.parse(String(r.ids)) as string[]
                    let at = top.length
                    while (at > 0 && top[at - 1]!.dist > sum) at--
                    top.splice(at, 0, { id: ids[i]!, seq: seqs[i]!, dist: sum })
                    if (top.length > k) top.pop()
                    if (top.length === k) worst = top[k - 1]!.dist
                }
            }
        }
        return top
    }
}

