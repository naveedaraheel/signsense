import { useEffect, useState } from "react";
import CameraView from "./components/CameraView";
import TextToSignPanel from "./components/TextToSignPanel";
import SettingsBar from "./components/SettingsBar";
import { applyPrefs, loadPrefs, savePrefs } from "./core/prefs";

export default function App() {
  const [prefs, setPrefs] = useState(loadPrefs);
  useEffect(() => { applyPrefs(document.documentElement, prefs); savePrefs(prefs); }, [prefs]);
  return (
    <div className="app">
      <a className="skip" href="#main">Skip to the camera and results</a>
      <header className="top">
        <div className="top-row">
          <div>
            <h1>SignSense</h1>
            <p>ASL and English, both ways. Everything runs on your device.</p>
          </div>
          <SettingsBar prefs={prefs} onChange={setPrefs} />
        </div>
        <details className="howto">
          <summary>How to use it</summary>
          <ol>
            <li>Choose where you are (clinic, bank or general), then press <strong>Start camera</strong>.</li>
            <li>Stand so your hands and upper body are in view, in good light.</li>
            <li>Sign one word, then rest your hands. The guesses appear with how sure the system is.</li>
            <li><strong>Tap the right word</strong> to confirm it (or “None of these”). Nothing is added until you confirm.</li>
            <li>When the sentence is right, press <strong>Speak</strong>.</li>
          </ol>
        </details>
      </header>
      <main id="main" tabIndex={-1}>
        <CameraView />
        <TextToSignPanel />
      </main>
    </div>
  );
}
