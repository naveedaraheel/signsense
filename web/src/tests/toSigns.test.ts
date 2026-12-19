import { describe, expect, it } from "vitest";
import { englishToSigns, type SignBook } from "../core/toSigns";

const book: SignBook = {
  dropped: ["i", "am", "is", "the", "a", "my", "do", "not"],
  map: { knee: ["KNEE"], ache: ["PAIN"], hurt: ["PAIN"], where: ["WHERE"], restroom: ["RESTROOM"], doctor: ["DOCTOR"], need: ["NEED"], "thank you": ["THANK_YOU"], pill: ["MEDICINE"] },
  glosses: ["KNEE", "PAIN", "WHERE", "RESTROOM", "DOCTOR", "NEED", "THANK_YOU", "MEDICINE", "ME"],
  has_clip: ["KNEE", "PAIN", "WHERE", "RESTROOM", "DOCTOR", "NEED", "THANK_YOU"],
};
const g = (t: string, p = []) => englishToSigns(t, book, p).signs.map((s) => s.gloss);

describe("englishToSigns", () => {
  it("drops words ASL does not sign and maps the rest", () => {
    expect(g("The doctor")).toEqual(["DOCTOR"]);
    const r = englishToSigns("I am a doctor", book);
    expect(r.signs.map((s) => s.gloss)).toEqual(["DOCTOR"]);
    expect(r.dropped).toEqual(["i", "am", "a"]);
  });
  it("handles plurals, contractions and two-word signs", () => {
    expect(g("Thank you")).toEqual(["THANK_YOU"]);
    expect(g("I don't need doctors")).toEqual(["NEED", "DOCTOR"]);
  });
  it("puts a single question word last", () => {
    expect(g("Where is the restroom?")).toEqual(["RESTROOM", "WHERE"]);
  });
  it("lists words with no sign and flags signs without a video", () => {
    const r = englishToSigns("pill hurts banana", book);
    expect(r.missing).toEqual(["banana"]);
    expect(r.signs.find((s) => s.gloss === "MEDICINE")?.hasClip).toBe(false);
  });
  it("prefers an exact phrase from the library", () => {
    const r = englishToSigns("My knee hurts.", book, [{ gloss: ["ME", "KNEE", "PAIN"], english: "My knee hurts.", question: false }]);
    expect(r.source).toBe("library");
    expect(r.signs.map((s) => s.gloss)).toEqual(["ME", "KNEE", "PAIN"]);
  });
  it("returns nothing for empty text", () => {
    expect(englishToSigns("  ?? ", book).source).toBe("none");
  });
});
