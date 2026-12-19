import { SCALES, THEMES, stepScale, type Prefs, type Theme } from "../core/prefs";

interface Props { prefs: Prefs; onChange: (p: Prefs) => void }

export default function SettingsBar({ prefs, onChange }: Props) {
  const pct = Math.round(prefs.scale * 100);
  return (
    <details className="settings">
      <summary className="btn btn--small">Display settings</summary>
      <div className="settings-body">
        <fieldset className="setting">
          <legend>Colours</legend>
          {THEMES.map((t) => (
            <label key={t.value} className="radio">
              <input type="radio" name="theme" value={t.value} checked={prefs.theme === t.value}
                onChange={() => onChange({ ...prefs, theme: t.value as Theme })} />
              {t.label}
            </label>
          ))}
        </fieldset>
        <div className="setting" role="group" aria-label="Text size">
          <span className="setting-label">Text size</span>
          <button type="button" className="btn btn--small" onClick={() => onChange({ ...prefs, scale: stepScale(prefs.scale, -1) })}
            disabled={prefs.scale === SCALES[0]} aria-label="Make text smaller">A−</button>
          <output className="scale-now" aria-live="polite">{pct}%</output>
          <button type="button" className="btn btn--small" onClick={() => onChange({ ...prefs, scale: stepScale(prefs.scale, 1) })}
            disabled={prefs.scale === SCALES[SCALES.length - 1]} aria-label="Make text larger">A+</button>
          <button type="button" className="btn btn--small" onClick={() => onChange({ ...prefs, scale: 1 })} disabled={prefs.scale === 1}>Reset</button>
        </div>
      </div>
    </details>
  );
}
