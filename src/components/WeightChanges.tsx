import { useState } from "react";

export interface WeightSnapshot {
  epoch: number;
  before: number[][][];
  after: number[][][];
  revealedFrom: number;
}

export default function WeightChanges({ snapshot }: { snapshot: WeightSnapshot | null }) {
  const [selectedLayer, setSelectedLayer] = useState<number | null>(null);
  if (!snapshot) {
    return <p className="weight-empty">Start training to see the weights before and after each epoch.</p>;
  }

  const { before, after, epoch, revealedFrom } = snapshot;
  const layer = selectedLayer ?? Math.min(revealedFrom, before.length - 1);
  const layerName = (index: number) =>
    index === 0 ? "Input" : index === before.length ? "Output" : `Hidden ${index}`;
  const updated = layer >= revealedFrom;
  return (
    <div className="weight-comparison">
      <div className="weight-toolbar">
        <p>Epoch {epoch} · {updated ? "Updated weights revealed" : "Waiting for backward pulse"}</p>
        <label>
          Layer{" "}
          <select value={selectedLayer ?? "auto"} onChange={(event) => {
            setSelectedLayer(event.target.value === "auto" ? null : Number(event.target.value));
          }}>
            <option value="auto">Follow playback</option>
            {before.map((_, index) => (
              <option key={index} value={index}>{layerName(index)} → {layerName(index + 1)}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="weight-scroll" tabIndex={0} role="region" aria-label="Before-and-after weight table">
        <table>
          <caption>{layerName(layer)} → {layerName(layer + 1)}</caption>
          <thead><tr><th scope="col">Connection</th><th scope="col">Before</th><th scope="col">After</th><th scope="col">Change</th></tr></thead>
          <tbody>
            {before[layer].flatMap((row, from) => row.map((weight, to) => {
              const next = after[layer][from][to];
              const delta = next - weight;
              return (
                <tr key={`${from}-${to}`}>
                  <th scope="row">{from + 1} → {to + 1}</th>
                  <td>{weight.toPrecision(5)}</td>
                  <td>{updated ? next.toPrecision(5) : "—"}</td>
                  <td>{updated ? `${delta > 0 ? "+" : ""}${delta.toPrecision(4)}` : "—"}</td>
                </tr>
              );
            }))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
