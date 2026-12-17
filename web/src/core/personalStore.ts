/** Browser storage for taught signs (IndexedDB). Used only after the user opts in; see FR-22. */
import type { PersonalBackend, Sample } from "./personal";

const DB = "signsense";
const STORE = "personal";
const KEY = "samples";
export const KEEP_FLAG = "signsense.keepPersonal"; // set only when the user ticks the box

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function run<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return open().then((db) => new Promise<T>((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    const req = fn(tx.objectStore(STORE));
    tx.oncomplete = () => { db.close(); resolve(req.result); };
    tx.onerror = tx.onabort = () => { db.close(); reject(tx.error); };
  }));
}

export const idbBackend: PersonalBackend = {
  async load(): Promise<Sample[]> {
    const v = await run("readonly", (s) => s.get(KEY));
    return Array.isArray(v) ? (v as Sample[]).filter((x) => typeof x?.gloss === "string" && x.seq instanceof Float32Array) : [];
  },
  async save(samples: Sample[]): Promise<void> { await run("readwrite", (s) => s.put(samples, KEY)); },
  async clear(): Promise<void> { await run("readwrite", (s) => s.delete(KEY)); },
};
