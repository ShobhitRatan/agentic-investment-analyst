import type { Horizon, MarketCode, RiskProfile } from "../api/types";
import { Segmented } from "../components/ui";
import { useUi, type Theme } from "../store/ui";

export function Settings() {
  const ui = useUi();
  return (
    <div className="max-w-2xl space-y-4">
      <section>
        <p className="eyebrow">This device</p>
        <h1 className="page-title">Settings</h1>
      </section>
      <section className="card space-y-4">
        <h2 className="text-sm font-semibold">Preferences</h2>
        <Row label="Default market">
          <Segmented<MarketCode>
            label="Default market"
            value={ui.market}
            onChange={ui.setMarket}
            options={[
              { value: "US", label: "US" },
              { value: "IN", label: "India" },
            ]}
          />
        </Row>
        <Row label="Risk profile" hint="Sets volatility target, maximum position and stop distance">
          <Segmented<RiskProfile>
            label="Risk profile"
            value={ui.riskProfile}
            onChange={ui.setRiskProfile}
            options={[
              { value: "conservative", label: "Conservative" },
              { value: "moderate", label: "Moderate" },
              { value: "aggressive", label: "Aggressive" },
            ]}
          />
        </Row>
        <Row label="Horizon">
          <Segmented<Horizon>
            label="Horizon"
            value={ui.horizon}
            onChange={ui.setHorizon}
            options={[
              { value: "1M", label: "1 month" },
              { value: "3M", label: "3 months" },
              { value: "12M", label: "12 months" },
            ]}
          />
        </Row>
        <Row label="Theme">
          <Segmented<Theme>
            label="Theme"
            value={ui.theme}
            onChange={ui.setTheme}
            options={[
              { value: "light", label: "Light" },
              { value: "dark", label: "Dark" },
            ]}
          />
        </Row>
      </section>
      <section className="card text-sm">
        <h2 className="font-semibold">Server settings</h2>
        <p className="muted mt-1">
          The LLM provider (local Ollama, an OpenAI-compatible host, Anthropic, or none), the data provider per market and API keys are set on the server in{" "}
          <code>backend/.env</code> (see <code>.env.example</code>). Editing them here needs user accounts, which come with the
          productization phase.
        </p>
      </section>
    </div>
  );
}

function Row({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div>
        <div className="text-sm">{label}</div>
        {hint && <div className="muted text-xs">{hint}</div>}
      </div>
      {children}
    </div>
  );
}
