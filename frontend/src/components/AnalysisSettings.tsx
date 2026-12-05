import type { Horizon, RiskProfile } from "../api/types";
import { useUi } from "../store/ui";
import { Segmented } from "./ui";

const HORIZONS: { value: Horizon; label: string }[] = [
  { value: "1M", label: "1M" },
  { value: "3M", label: "3M" },
  { value: "12M", label: "12M" },
];
const PROFILES: { value: RiskProfile; label: string }[] = [
  { value: "conservative", label: "Conservative" },
  { value: "moderate", label: "Moderate" },
  { value: "aggressive", label: "Aggressive" },
];

/** Horizon + risk profile for agent runs. One shared setting: changing it here changes it everywhere. */
export function AnalysisSettings() {
  const horizon = useUi((s) => s.horizon);
  const riskProfile = useUi((s) => s.riskProfile);
  const setHorizon = useUi((s) => s.setHorizon);
  const setRiskProfile = useUi((s) => s.setRiskProfile);
  return (
    <>
      <Segmented label="Horizon" value={horizon} onChange={setHorizon} options={HORIZONS} />
      <Segmented label="Risk profile" value={riskProfile} onChange={setRiskProfile} options={PROFILES} />
    </>
  );
}
