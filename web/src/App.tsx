import { useEffect, useState } from "react";
import CameraView from "./components/CameraView";
import TextToSignPanel from "./components/TextToSignPanel";
import SettingsBar from "./components/SettingsBar";
import PrivacyNotice from "./components/PrivacyNotice";
import { applyPrefs, loadPrefs, loadRemember, savePrefs, setRemember } from "./core/prefs";

export default function App() {
  const [prefs, setPrefs] = useState(loadPrefs);
  const [remember, setRem] = useState(loadRemember);
  const [notice, setNotice] = useState(() => !loadRemember()); // shown on first run and until the person agrees to be remembered
  useEffect(() => { applyPrefs(document.documentElement, prefs); savePrefs(prefs); }, [prefs]);
  return (
    <div className="app">
      <PrivacyNotice open={notice} remember={remember} onDone={(r) => { setRem(r); setRemember(r, prefs); setNotice(false); }} />
      <a className="skip" href="#main">Skip to the camera and results</a>
      <header className="top">
        <div className="top-row">
          <div>
            <h1>SignSense</h1>
            <p>ASL and English, both ways. Everything runs on your device.</p>
          </div>
          <div className="top-actions">
            <SettingsBar prefs={prefs} onChange={setPrefs} />
            <button type="button" className="btn btn--small" onClick={() => setNotice(true)}>Privacy notice</button>
          </div>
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
        <CameraView prefs={prefs} />
        <TextToSignPanel />
      </main>
    </div>
  );
}
