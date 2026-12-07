// Shared types: PRD Section 14. Mirror in Python where needed.
export type Scenario = "general" | "clinic" | "bank";

export interface Landmarks {            // one frame
  t: number;                     // timestamp ms
  leftHand?: number[][];         // 21 x [x,y,z]
  rightHand?: number[][];
  pose?: number[][];             // kept subset
  face?: number[][];             // kept subset
}

export interface SignCandidate { gloss: string; prob: number; }
export interface SegmentResult { start: number; end: number; topK: SignCandidate[]; }

export interface WordResult {           // after re-ranking
  gloss: string;
  english: string;
  confidence: number;            // 0..1
  alternatives: SignCandidate[];
}

export interface Utterance {
  words: WordResult[];
  isQuestion: boolean;
  sentence: string;              // editable
  confirmed: boolean;
}

export interface AvatarClip { gloss: string; fps: number; frames: Landmarks[]; }

export interface UserSettings {
  textScale: number; theme: "light" | "dark" | "contrast";
  dominantHand: "left" | "right"; confidenceThreshold: number;
  saveHistory: boolean; speechRate: number;
}
