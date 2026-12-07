import CameraView from "./components/CameraView";

export default function App() {
  return (
    <div className="app">
      <header className="top">
        <h1>SignSense</h1>
        <p>ASL and English, both ways. Everything runs on your device.</p>
      </header>
      <main>
        <CameraView />
      </main>
    </div>
  );
}
