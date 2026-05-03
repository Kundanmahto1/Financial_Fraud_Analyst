import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  Database,
  Gauge,
  Pause,
  Play,
  Radio,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { getJson, liveSocketUrl, postJson } from "./lib/api";

const tabs = [
  { id: "feed", label: "Live Feed", icon: Radio },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "explain", label: "Explainability", icon: Search },
  { id: "performance", label: "Performance", icon: Gauge },
  { id: "insights", label: "Data Insights", icon: Database },
];

const statusColors = {
  NORMAL: "#23845c",
  LOW: "#b88705",
  MEDIUM: "#d36b1d",
  HIGH: "#c43737",
  CRITICAL: "#841f34",
};

const statusOrder = ["NORMAL", "LOW", "MEDIUM", "HIGH", "CRITICAL"];

function cx(...names) {
  return names.filter(Boolean).join(" ");
}

function money(value) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  }).format(value || 0);
}

function pct(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "N/A";
  }
  return `${Math.round((value || 0) * 1000) / 10}%`;
}

function labelText(value) {
  if (value === null || value === undefined) return "Unknown";
  return Number(value) === 1 ? "Fraud" : "Legit";
}

function App() {
  // Global State
  const [domains, setDomains] = useState([]);
  const [activeDomain, setActiveDomain] = useState(null);
  const [apiStatus, setApiStatus] = useState("ok");
  const [connection, setConnection] = useState("connecting");
  const [wallTxData, setWallTxData] = useState({}); // { domain: { count, alerts, lastScore, history: [] } }

  // Per-domain Detail State
  const [activeTab, setActiveTab] = useState("feed");
  const [transactions, setTransactions] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [analytics, setAnalytics] = useState({ timeline: [], status_counts: {}, amount_buckets: [] });
  const [modelStats, setModelStats] = useState({ benchmark: [], selected_models: [] });
  const [eda, setEda] = useState(null);
  const [selected, setSelected] = useState(null);
  const [streamRunning, setStreamRunning] = useState(false);
  const [threshold, setThreshold] = useState(50);
  const thresholdBootstrappedRef = useRef(new Set());
  const domainVisitRef = useRef(0);
  const activeDomainRef = useRef(activeDomain);
  activeDomainRef.current = activeDomain;

  // Poll for domain list
  useEffect(() => {
    async function fetchDomains() {
      try {
        const res = await getJson("/domains");
        setDomains(res.domains || []);
        setApiStatus("ok");
      } catch (e) {
        setApiStatus("offline");
      }
    }
    fetchDomains();
    const timer = setInterval(fetchDomains, 5000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!domains.length) {
      setActiveDomain(null);
      return;
    }
    if (!activeDomain || !domains.some((domain) => domain.id === activeDomain)) {
      setActiveDomain(domains[0].id);
    }
  }, [domains, activeDomain]);

  useEffect(() => {
    domainVisitRef.current += 1;
    setSelected(null);
    setThreshold(50);
    setTransactions([]);
    setAlerts([]);
    setMetrics(null);
    setAnalytics({ timeline: [], status_counts: {}, amount_buckets: [] });
    setEda(null);
    setModelStats({ benchmark: [], selected_models: [] });
  }, [activeDomain]);

  useEffect(() => {
    if (!activeDomain || !metrics) return;
    const visitKey = `${activeDomain}:${domainVisitRef.current}`;
    if (thresholdBootstrappedRef.current.has(visitKey)) return;
    const suggested = metrics.suggested_threshold;
    if (suggested != null && metrics.total_transactions >= 15) {
      setThreshold(suggested);
      thresholdBootstrappedRef.current.add(visitKey);
    }
  }, [activeDomain, metrics]);

  // Poll for active domain details
  useEffect(() => {
    if (!activeDomain) return;
    async function refreshDomain() {
      try {
        const [txData, alertData, metricsData, analyticsData, modelData, edaData, statusData] =
          await Promise.all([
            getJson(`/domains/${activeDomain}/transactions?limit=150`),
            getJson(`/domains/${activeDomain}/alerts?limit=50`),
            getJson(`/domains/${activeDomain}/metrics?threshold=${threshold}`),
            getJson(`/domains/${activeDomain}/analytics`),
            getJson(`/domains/${activeDomain}/model-stats`),
            getJson(`/domains/${activeDomain}/eda-insights`).catch(() => null),
            getJson(`/domains/${activeDomain}/status`),
          ]);
        setTransactions(txData.transactions || txData || []);
        setAlerts(alertData.alerts || alertData || []);
        setMetrics(metricsData);
        setAnalytics(analyticsData);
        setModelStats(modelData);
        setEda(edaData);
        setStreamRunning(statusData.status === "running");
        setApiStatus("ok");
        setSelected((current) => {
          if (current && txData?.transactions?.some((t) => t.tx_id === current.tx_id)) {
            return current;
          }
          return txData?.transactions?.[0] || null;
        });
      } catch {
        setApiStatus("offline");
      }
    }
    refreshDomain();
    const timer = window.setInterval(refreshDomain, 4000);
    return () => window.clearInterval(timer);
  }, [activeDomain, threshold]);

  // WebSocket: one connection; filter by activeDomainRef so tab switches do not mix streams.
  useEffect(() => {
    let socket = null;
    let cancelled = false;
    let attempt = 0;

    function connect() {
      if (cancelled) return;
      socket = new WebSocket(liveSocketUrl());
      socket.addEventListener("open", () => {
        attempt = 0;
        setConnection("live");
      });
      socket.addEventListener("close", () => {
        setConnection("offline");
        if (cancelled) return;
        const delay = Math.min(30_000, 1000 * 2 ** attempt);
        attempt += 1;
        window.setTimeout(connect, delay);
      });
      socket.addEventListener("error", () => {
        socket?.close();
      });
      socket.addEventListener("message", (event) => {
        const message = JSON.parse(event.data);
        if (message.type !== "transaction") return;
        const tx = message.payload;
        const domain = tx.domain || "kaggle_cc";
        const tabDomain = activeDomainRef.current;

        setWallTxData((prev) => {
          const current = prev[domain] || { count: 0, alerts: 0, history: [] };
          const history = [...current.history, tx.fraud_score].slice(-20);
          return {
            ...prev,
            [domain]: {
              count: current.count + 1,
              alerts: current.alerts + (tx.is_alert ? 1 : 0),
              lastScore: tx.fraud_score,
              history
            }
          };
        });

        if (domain !== tabDomain) return;

        setTransactions((current) => [tx, ...current].slice(0, 150));
        if (tx.is_alert) {
          setAlerts((current) => [tx, ...current].slice(0, 50));
        }
        setSelected((current) => current || tx);
      });
    }

    connect();
    return () => {
      cancelled = true;
      socket?.close();
    };
  }, []);

  async function toggleStream(domainId, currentStatus) {
    const endpoint = currentStatus === "running" ? "stop" : "start";
    await postJson(`/domains/${domainId}/stream/${endpoint}`);
    // Optimistic update
    setDomains(prev => prev.map(d => 
      d.id === domainId ? { ...d, stream_status: currentStatus === "running" ? "stopped" : "running" } : d
    ));
    if (domainId === activeDomain) {
      setStreamRunning(currentStatus !== "running");
    }
  }

  const activeDomainMeta = domains.find((domain) => domain.id === activeDomain) || domains[0] || null;
  const currentDomainId = activeDomainMeta?.id || activeDomain;
  const selectedRecord = selected || alerts[0] || transactions[0];
  const activeSection = tabs.find((tab) => tab.id === activeTab);

  // Initial empty state before the API domain registry responds.
  if (!activeDomainMeta) {
    return (
      <div className="empty-shell">
        <header className="empty-header">
          <div className="brand">
            <ShieldCheck size={32} />
            <div>
              <strong>Fraud Analyst</strong>
              <span>Multi-domain monitoring system</span>
            </div>
          </div>
          <div className="sidebar-status">
            <span className={cx("pulse", connection === "live" && "on")} />
            <span>{connection === "live" ? "Live" : "Reconnecting..."}</span>
          </div>
        </header>
        <main className="empty-main">
          <EmptyState title="No Datasets Registered" body="Waiting for the API domain registry." />
        </main>
      </div>
    );
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <ShieldCheck size={30} aria-hidden="true" />
          <div>
            <strong>Fraud Analyst</strong>
            <span>Live fraud operations</span>
          </div>
        </div>

        <div className="sidebar-domain-info">
          <h3>{activeDomainMeta?.name}</h3>
          <span className={cx("badge", streamRunning && "active")}>
            {streamRunning ? "Streaming" : "Paused"}
          </span>
          <p>{activeDomainMeta?.description}</p>
        </div>

        <nav className="tabs" aria-label="Dashboard tabs">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                type="button"
                title={tab.label}
                className={cx("tab", activeTab === tab.id && "active")}
                onClick={() => setActiveTab(tab.id)}
              >
                <Icon size={18} aria-hidden="true" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-status">
          <span className={cx("pulse", connection === "live" && "on")} />
          <span>
            {connection === "live" ? "WebSocket live" : "WebSocket reconnecting"}
            {apiStatus === "offline" ? " · API unreachable" : ""}
          </span>
        </div>
      </aside>

      <main className="workspace">
        <DomainTabs
          domains={domains}
          activeDomain={currentDomainId}
          statsByDomain={wallTxData}
          onSelect={setActiveDomain}
          onToggle={toggleStream}
        />

        <header className="topbar">
          <div>
            <h1>{activeDomainMeta?.name}</h1>
            <p>{activeSection?.label} | {metrics?.total_transactions || 0} transactions scored</p>
          </div>
          <div className="topbar-actions">
            <MetricPill
              label="Alert Rate"
              value={pct(metrics?.fraud_rate)}
              tone="amber"
              hint={
                metrics?.operational_alert_rate != null &&
                metrics.operational_alert_rate !== metrics?.fraud_rate
                  ? `Ingest policy ${pct(metrics.operational_alert_rate)}`
                  : undefined
              }
            />
            <MetricPill label="Recall" value={pct(metrics?.recall)} tone="blue" />
            <button
              type="button"
              className="icon-command"
              title={activeDomainMeta?.stream_available === false ? "Stream CSV missing" : streamRunning ? "Pause stream" : "Start stream"}
              disabled={activeDomainMeta?.stream_available === false}
              onClick={() => toggleStream(currentDomainId, streamRunning ? "running" : "stopped")}
            >
              {streamRunning ? <Pause size={18} /> : <Play size={18} />}
              <span>{streamRunning ? "Pause" : "Start"}</span>
            </button>
          </div>
        </header>

        {activeTab === "feed" && (
          <LiveFeed
            transactions={transactions}
            selectedId={selectedRecord?.tx_id}
            onSelect={setSelected}
          />
        )}
        {activeTab === "analytics" && (
          <Analytics analytics={analytics} transactions={transactions} />
        )}
        {activeTab === "explain" && <Explainability record={selectedRecord} />}
        {activeTab === "performance" && (
          <Performance
            metrics={metrics}
            modelStats={modelStats}
            threshold={threshold}
            onThreshold={setThreshold}
          />
        )}
        {activeTab === "insights" && (
          <DataInsights eda={eda} modelStats={modelStats} analytics={analytics} />
        )}
      </main>
    </div>
  );
}

function DomainTabs({ domains, activeDomain, statsByDomain, onSelect, onToggle }) {
  return (
    <div className="dataset-tabs" role="tablist" aria-label="Dataset domains">
      {domains.map((domain) => {
        const stats = statsByDomain[domain.id] || { count: 0, alerts: 0, lastScore: 0 };
        const isActive = domain.id === activeDomain;
        const isRunning = domain.stream_status === "running";
        const sourceReady = domain.stream_available !== false;
        const lastScore = Number(stats.lastScore || 0);

        return (
          <div key={domain.id} className={cx("dataset-tab", isActive && "active", !sourceReady && "missing")}>
            <button
              type="button"
              role="tab"
              aria-selected={isActive}
              className="dataset-tab-main"
              title={domain.description || domain.name}
              onClick={() => onSelect(domain.id)}
            >
              <span className={cx("dataset-tab-dot", isRunning && "running")} />
              <span className="dataset-tab-copy">
                <strong>{domain.name}</strong>
                <span>
                  {sourceReady
                    ? `${stats.count.toLocaleString()} tx | ${stats.alerts.toLocaleString()} alerts`
                    : "stream CSV missing"}
                </span>
              </span>
              <span className="dataset-tab-score" style={{ color: scoreColor(lastScore) }}>
                {lastScore.toFixed(1)}
              </span>
            </button>
            <button
              type="button"
              className="dataset-tab-action"
              title={!sourceReady ? "Stream CSV missing" : isRunning ? `Pause ${domain.name}` : `Start ${domain.name}`}
              disabled={!sourceReady}
              onClick={() => onToggle(domain.id, domain.stream_status)}
            >
              {isRunning ? <Pause size={15} /> : <Play size={15} />}
            </button>
          </div>
        );
      })}
    </div>
  );
}

function MetricPill({ label, value, tone, hint }) {
  return (
    <div className={cx("metric-pill", tone)} title={hint || undefined}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function RiskBadge({ status }) {
  return (
    <span className={cx("risk-badge", status?.toLowerCase())}>
      <span style={{ background: statusColors[status] || "#667085" }} />
      {status || "NORMAL"}
    </span>
  );
}

function scoreColor(score) {
  if (score >= 85) return statusColors.CRITICAL;
  if (score >= 70) return statusColors.HIGH;
  if (score >= 50) return statusColors.MEDIUM;
  if (score >= 30) return statusColors.LOW;
  return statusColors.NORMAL;
}

function LiveFeed({ transactions, selectedId, onSelect }) {
  return (
    <section className="surface">
      <div className="section-head">
        <div>
          <h2>Transaction Stream</h2>
          <p>Latest scored payment events</p>
        </div>
        <Activity size={22} aria-hidden="true" />
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Transaction</th>
              <th>Amount</th>
              <th>Score</th>
              <th>Prediction</th>
              <th>Actual Label</th>
              <th>Time</th>
            </tr>
          </thead>
          <tbody>
            {transactions.map((tx) => (
              <tr
                key={tx.tx_id}
                className={cx(selectedId === tx.tx_id && "selected")}
                onClick={() => onSelect(tx)}
              >
                <td className="mono">{tx.tx_id}</td>
                <td>{money(tx.amount)}</td>
                <td>
                  <ScoreMeter value={tx.fraud_score} />
                </td>
                <td>
                  <RiskBadge status={tx.risk_status} />
                </td>
                <td>
                  <LabelBadge value={tx.actual_class} />
                </td>
                <td>{new Date(tx.event_time).toLocaleTimeString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function LabelBadge({ value }) {
  const label = labelText(value);
  return <span className={cx("label-badge", label.toLowerCase())}>{label}</span>;
}

function ScoreMeter({ value }) {
  const score = Number(value || 0);
  return (
    <div className="score-meter">
      <div style={{ width: `${score}%`, background: scoreColor(score) }} />
      <strong>{score.toFixed(1)}</strong>
    </div>
  );
}

function Analytics({ analytics, transactions }) {
  const timeline = useMemo(() => {
    const records = analytics.timeline?.length ? analytics.timeline : transactions;
    return records.slice(-80).map((item, index) => ({
      index,
      score: item.fraud_score,
      amount: item.amount,
      alert: item.is_alert ? 1 : 0,
      label: new Date(item.event_time).toLocaleTimeString(),
    }));
  }, [analytics.timeline, transactions]);

  const statusData = statusOrder.map((status) => ({
    name: status,
    value: analytics.status_counts?.[status] || 0,
  }));
  const truthData = [
    { name: "Legit", value: analytics.ground_truth_counts?.legit || 0, fill: "#76a783" },
    { name: "Fraud", value: analytics.ground_truth_counts?.fraud || 0, fill: "#c45143" },
  ];
  const source = analytics.source_summary || {};

  return (
    <div className="grid analytics-grid">
      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Domain Stream Source</h2>
            <p>Holdout stream split for the active dataset</p>
          </div>
          <Database size={22} aria-hidden="true" />
        </div>
        <div className="analytics-cards">
          <MetricPill label="Source Rows" value={(source.total || 0).toLocaleString()} tone="blue" />
          <MetricPill label="Source Fraud" value={(source.fraud || 0).toLocaleString()} tone="amber" />
          <MetricPill label="Source Rate" value={pct(source.fraud_rate)} tone="green" />
          <MetricPill label="Streamed Fraud" value={(analytics.ground_truth_counts?.fraud || 0).toLocaleString()} tone="amber" />
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Fraud Score Timeline</h2>
            <p>Live risk movement</p>
          </div>
          <Zap size={22} aria-hidden="true" />
        </div>
        <div className="chart">
          <ResponsiveContainer>
            <AreaChart data={timeline}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="label" minTickGap={32} />
              <YAxis domain={[0, 100]} />
              <Tooltip />
              <Area type="monotone" dataKey="score" stroke="#1f6f78" fill="#cfe8ea" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Transaction Volume</h2>
            <p>Actual events scored per minute</p>
          </div>
          <Activity size={22} aria-hidden="true" />
        </div>
        <div className="chart compact">
          <ResponsiveContainer>
            <BarChart data={analytics.volume_by_minute || []}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="minute" minTickGap={24} />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="volume" fill="#1f6f78" />
              <Bar dataKey="alerts" fill="#c45143" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="surface">
        <div className="section-head">
          <div>
            <h2>Prediction Mix</h2>
            <p>Risk tiers assigned by the model</p>
          </div>
          <AlertTriangle size={22} aria-hidden="true" />
        </div>
        <div className="chart compact">
          <ResponsiveContainer>
            <PieChart>
              <Pie data={statusData} dataKey="value" nameKey="name" outerRadius={88} innerRadius={48}>
                {statusData.map((entry) => (
                  <Cell key={entry.name} fill={statusColors[entry.name]} />
                ))}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="surface">
        <div className="section-head">
          <div>
            <h2>Ground Truth</h2>
            <p>Labels encountered in the streamed database rows</p>
          </div>
          <Database size={22} aria-hidden="true" />
        </div>
        <div className="chart compact">
          <ResponsiveContainer>
            <PieChart>
              <Pie data={truthData} dataKey="value" nameKey="name" outerRadius={88} innerRadius={48}>
                {truthData.map((entry) => (
                  <Cell key={entry.name} fill={entry.fill} />
                ))}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Score Distribution</h2>
            <p>Live model scores grouped by risk range</p>
          </div>
          <BarChart3 size={22} aria-hidden="true" />
        </div>
        <div className="chart compact">
          <ResponsiveContainer>
            <BarChart data={analytics.score_buckets || []}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="bucket" />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" fill="#1f6f78" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Amount Buckets</h2>
            <p>Flagged vs normal amounts from scored rows</p>
          </div>
          <BarChart3 size={22} aria-hidden="true" />
        </div>
        <div className="chart compact">
          <ResponsiveContainer>
            <BarChart data={analytics.amount_buckets || []}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="bucket" />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="normal" stackId="a" fill="#76a783" />
              <Bar dataKey="alerts" stackId="a" fill="#c45143" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}

function Explainability({ record }) {
  if (!record) {
    return <EmptyState title="No Transactions" body="Waiting for stream data." />;
  }

  const contributions = record.shap_values?.feature_contributions || [];
  return (
    <div className="grid explain-grid">
      <section className="surface">
        <div className="section-head">
          <div>
            <h2>{record.tx_id}</h2>
            <p>{money(record.amount)} at {new Date(record.event_time).toLocaleString()}</p>
          </div>
          <RiskBadge status={record.risk_status} />
        </div>

        <div className="hero-score">
          <span>Fraud Score</span>
          <strong>{Number(record.fraud_score).toFixed(1)}</strong>
        </div>

        <div className="model-bars">
          {Object.entries(record.model_scores || {}).map(([model, value]) => (
            <div className="model-row" key={model}>
              <span>{model.replace("_", " ")}</span>
              <ScoreMeter value={value} />
            </div>
          ))}
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>SHAP-style Drivers</h2>
            <p>{record.shap_values?.narrative}</p>
          </div>
          <BrainCircuit size={22} aria-hidden="true" />
        </div>
        <div className="contributions">
          {contributions.map((item) => {
            const width = Math.min(Math.abs(item.impact) * 12, 100);
            const positive = item.impact >= 0;
            return (
              <div className="contribution" key={item.feature}>
                <div>
                  <strong>{item.feature}</strong>
                  <span>{item.direction} | value {item.value}</span>
                </div>
                <div className="impact-track">
                  <span
                    className={positive ? "positive" : "negative"}
                    style={{ width: `${width}%` }}
                  />
                </div>
                <b>{item.impact.toFixed(2)}</b>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}

function Performance({ metrics, modelStats, threshold, onThreshold }) {
  const matrix = metrics?.confusion_matrix || { tp: 0, fp: 0, tn: 0, fn: 0 };
  return (
    <div className="grid performance-grid">
      <section className="surface">
        <div className="section-head">
          <div>
            <h2>Threshold</h2>
            <p>Precision and recall tradeoff</p>
          </div>
          <SlidersHorizontal size={22} aria-hidden="true" />
        </div>
        <input
          className="slider"
          type="range"
          min="0"
          max="100"
          value={threshold}
          onChange={(event) => onThreshold(Number(event.target.value))}
        />
        <div className="threshold-value">{threshold}</div>
        <div className="metric-grid">
          <MetricPill label="Precision" value={pct(metrics?.precision)} tone="green" />
          <MetricPill label="Recall" value={pct(metrics?.recall)} tone="blue" />
          <MetricPill label="F1" value={pct(metrics?.f1)} tone="amber" />
        </div>
      </section>

      <section className="surface">
        <div className="section-head">
          <div>
            <h2>Confusion Matrix</h2>
            <p>{metrics?.labeled_count || 0} labeled transactions</p>
          </div>
          <Gauge size={22} aria-hidden="true" />
        </div>
        <div className="matrix">
          <MatrixCell label="TP" value={matrix.tp} tone="green" />
          <MatrixCell label="FP" value={matrix.fp} tone="amber" />
          <MatrixCell label="FN" value={matrix.fn} tone="red" />
          <MatrixCell label="TN" value={matrix.tn} tone="blue" />
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Model Benchmark</h2>
            <p>Primary metric: {modelStats?.primary_metric || "AUC-PR"}</p>
          </div>
          <BrainCircuit size={22} aria-hidden="true" />
        </div>
        <div className="chart">
          <ResponsiveContainer>
            <LineChart data={modelStats?.benchmark || []}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="model" interval={0} angle={-12} textAnchor="end" height={64} />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Line dataKey="auc_pr" stroke="#1f6f78" strokeWidth={3} />
              <Line dataKey="f1" stroke="#c45143" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}

function MatrixCell({ label, value, tone }) {
  return (
    <div className={cx("matrix-cell", tone)}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function DataInsights({ eda, modelStats, analytics }) {
  const topModels = [...(modelStats?.benchmark || [])]
    .sort((a, b) => b.auc_pr - a.auc_pr)
    .slice(0, 5);
  const featureColumns = eda?.high_signal_features || eda?.feature_columns?.slice(0, 24) || [];

  return (
    <div className="grid insights-grid">
      <section className="surface">
        <div className="section-head">
          <div>
            <h2>Dataset Info</h2>
            <p>{eda?.dataset || "Domain details"}</p>
          </div>
          <Database size={22} aria-hidden="true" />
        </div>
        <div className="stat-list">
          <div><span>Total Rows</span><strong>{(eda?.rows || 0).toLocaleString()}</strong></div>
          <div><span>Fraud Rows</span><strong>{(eda?.fraud_rows || 0).toLocaleString()}</strong></div>
          <div><span>Fraud Rate</span><strong>{pct(eda?.fraud_rate)}</strong></div>
          <div><span>Stream Rows</span><strong>{(eda?.stream_rows || 0).toLocaleString()}</strong></div>
        </div>
      </section>

      <section className="surface">
        <div className="section-head">
          <div>
            <h2>Feature Schema</h2>
            <p>{eda?.feature_columns?.length || 0} engineered model features</p>
          </div>
          <Zap size={22} aria-hidden="true" />
        </div>
        <div className="feature-chip-list">
          {featureColumns.length ? (
            featureColumns.map((feature) => <span key={feature}>{feature}</span>)
          ) : (
            <span>No schema loaded</span>
          )}
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Top Benchmarks</h2>
            <p>Current model comparison</p>
          </div>
          <BrainCircuit size={22} aria-hidden="true" />
        </div>
        <div className="benchmark-list">
          {topModels.map((model) => (
            <div key={model.model} className="benchmark-row">
              <span>{model.model}</span>
              <ScoreMeter value={(model.auc_pr || 0) * 100} />
              <b>{model.auc_pr?.toFixed(2)}</b>
            </div>
          ))}
        </div>
      </section>

      <section className="surface wide">
        <div className="section-head">
          <div>
            <h2>Risk Tier Counts</h2>
            <p>Stored stream distribution</p>
          </div>
          <BarChart3 size={22} aria-hidden="true" />
        </div>
        <div className="chart compact">
          <ResponsiveContainer>
            <BarChart data={statusOrder.map((status) => ({ status, count: analytics.status_counts?.[status] || 0 }))}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="status" />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" fill="#1f6f78" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}

function EmptyState({ title, body }) {
  return (
    <section className="surface empty">
      <h2>{title}</h2>
      <p>{body}</p>
    </section>
  );
}

export default App;
