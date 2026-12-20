import { useEffect, useRef, useState } from "react";

interface Props { open: boolean; remember: boolean; onDone: (remember: boolean) => void }

/** First-run privacy notice and consent (FR-22). Nothing is stored unless the box is ticked. */
export default function PrivacyNotice({ open, remember, onDone }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const [rem, setRem] = useState(remember);
  useEffect(() => {
    const d = ref.current;
    if (!d || typeof d.showModal !== "function") return;
    if (open && !d.open) { setRem(remember); d.showModal(); }
    if (!open && d.open) d.close();
  }, [open, remember]);
  return (
    <dialog ref={ref} className="notice" aria-labelledby="notice-h" onCancel={(e) => { e.preventDefault(); onDone(rem); }}>
      <h2 id="notice-h">Before you start: your privacy</h2>
      <ul>
        <li><strong>Your camera picture stays on this device.</strong> It is turned into hand, body and face points inside your browser. No video is recorded or uploaded.</li>
        <li><strong>No account, no analytics, no tracking.</strong></li>
        <li><strong>Nothing is saved unless you choose.</strong> Your settings and any signs you teach the app are kept on this device only if you tick the box below (or the box in the teaching section).</li>
        <li>When the app starts, your browser downloads the tracking models. Unless this copy is set up for offline use, they come from Google and jsDelivr servers, which can see your internet address, as any website can.</li>
        <li><strong>SignSense can be wrong:</strong> in our tests its first guess was right about 4 times in 10. Always check the words before speaking. It is not a replacement for a human interpreter, especially for medical, legal or emergency situations.</li>
      </ul>
      <label className="check">
        <input type="checkbox" checked={rem} onChange={(e) => setRem(e.target.checked)} />
        Remember my settings and this choice on this device
      </label>
      <button type="button" className="btn btn--primary" onClick={() => onDone(rem)} autoFocus>I understand, continue</button>
    </dialog>
  );
}
