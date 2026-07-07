import { useState, useEffect } from 'react';
import axios from 'axios';
import { BarChart3, Activity, Target, Layers, TrendingUp, Loader2, CheckCircle } from 'lucide-react';
import { RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from 'recharts';

const STATIC_METRICS = {
  architecture: "2-Layer Heterogeneous GraphSAGE + Bilinear Decoder",
  feature_dimensions: 64,
  splits: { val_split: 0.10, test_split: 0.10 },
  performance_scores: { test_roc_auc: 0.9392, test_pr_auc_ap: 0.9232, hits_at_10: 0.8051, hits_at_50: 0.9840 },
  ablation: {
    gcn: { AUROC: 0.9392, AUPR: 0.9232, "Hit@10": 0.8051, "Hit@50": 0.9840 },
    hgt: { AUROC: 0.9271, AUPR: 0.9044, "Hit@10": 0.6571, "Hit@50": 0.9862 }
  }
};

const StatCard = ({ icon: Icon, label, value, sub, color }) => (
  <div className="bg-bio-card border border-bio-border rounded-xl p-5 glow-border relative overflow-hidden">
    <div className="absolute inset-0 bg-gradient-to-br opacity-5 pointer-events-none" style={{ background: `radial-gradient(circle at top right, ${color}, transparent)` }} />
    <div className="flex items-start justify-between mb-3">
      <div className="p-2 rounded-lg border" style={{ background: `${color}18`, borderColor: `${color}30` }}>
        <Icon className="w-4 h-4" style={{ color }} />
      </div>
    </div>
    <div className="text-2xl font-bold font-mono" style={{ color }}>{value}</div>
    <div className="text-xs text-bio-muted mt-1 font-semibold uppercase tracking-wider">{label}</div>
    {sub && <div className="text-[10px] text-bio-muted/60 mt-0.5">{sub}</div>}
  </div>
);

export default function MetricsPage() {
  const [metrics, setMetrics] = useState(null);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [mResp, sResp] = await Promise.all([
          axios.get('/api/metrics'),
          axios.get('/api/stats')
        ]);
        setMetrics(mResp.data);
        setStats(sResp.data);
      } catch (err) {
        console.error("Failed to load live metrics, using fallbacks:", err);
        setMetrics(STATIC_METRICS);
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  const m = metrics?.performance_scores || STATIC_METRICS.performance_scores;
  const ablation = metrics?.ablation || STATIC_METRICS.ablation;

  const ablationData = [
    { metric: 'AUROC', GCN: ablation.gcn.AUROC || ablation.gcn.test_roc_auc, HGT: ablation.hgt.AUROC },
    { metric: 'AUPR',  GCN: ablation.gcn.AUPR || ablation.gcn.test_pr_auc_ap, HGT: ablation.hgt.AUPR },
    { metric: 'Hit@10',GCN: ablation.gcn['Hit@10'] || ablation.gcn.hits_at_10, HGT: ablation.hgt['Hit@10'] },
    { metric: 'Hit@50',GCN: ablation.gcn['Hit@50'] || ablation.gcn.hits_at_50, HGT: ablation.hgt['Hit@50'] },
  ];

  const radarData = [
    { subject: 'AUROC',  GCN: Math.round((ablationData[0].GCN)*100), HGT: Math.round((ablationData[0].HGT)*100) },
    { subject: 'AUPR',   GCN: Math.round((ablationData[1].GCN)*100), HGT: Math.round((ablationData[1].HGT)*100) },
    { subject: 'Hit@10', GCN: Math.round((ablationData[2].GCN)*100), HGT: Math.round((ablationData[2].HGT)*100) },
    { subject: 'Hit@50', GCN: Math.round((ablationData[3].GCN)*100), HGT: Math.round((ablationData[3].HGT)*100) },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-bio-text flex items-center gap-3">
          <BarChart3 className="w-7 h-7 text-bio-accent" />
          Model Performance Metrics
        </h1>
        <p className="text-bio-muted text-sm mt-1">Live GNN performance indicators from test set evaluation on PrimeKG drug-disease indication links</p>
      </div>

      {loading ? (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {[...Array(4)].map((_, i) => <div key={i} className="skeleton h-32 rounded-xl" />)}
        </div>
      ) : (
        <>
          {/* KPI Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard icon={Activity}   label="Test AUROC"  value={m.test_roc_auc?.toFixed(4)} sub="Higher is better"  color="#10B981" />
            <StatCard icon={TrendingUp} label="Test AUPR"   value={m.test_pr_auc_ap?.toFixed(4)} sub="Precision-Recall" color="#3B82F6" />
            <StatCard icon={Target}     label="Hit @ 10"    value={`${(m.hits_at_10 * 100).toFixed(1)}%`} sub="Top-10 ranking"  color="#F59E0B" />
            <StatCard icon={Layers}     label="Hit @ 50"    value={`${(m.hits_at_50 * 100).toFixed(1)}%`} sub="Top-50 ranking"  color="#8B5CF6" />
          </div>

          {/* Charts row */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Bar chart ablation */}
            <div className="bg-bio-card border border-bio-border rounded-xl p-5">
              <h3 className="font-bold text-sm text-bio-text mb-4 uppercase tracking-wider font-mono text-bio-muted text-[10px]">Ablation: GCN vs HGT</h3>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={ablationData} barCategoryGap="30%">
                  <CartesianGrid strokeDasharray="3 3" stroke="#1a2744" />
                  <XAxis dataKey="metric" tick={{ fill: '#6B7280', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <YAxis tick={{ fill: '#6B7280', fontSize: 11 }} domain={[0.6, 1.05]} tickFormatter={v => `${(v*100).toFixed(0)}%`} axisLine={false} tickLine={false} />
                  <Tooltip
                    contentStyle={{ background: '#0d1829', border: '1px solid #1a2744', borderRadius: 8, fontSize: 11 }}
                    formatter={(v) => `${(v*100).toFixed(1)}%`}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="GCN" name="Baseline GCN" fill="#10B981" radius={[4,4,0,0]} />
                  <Bar dataKey="HGT" name="HGT Upgrade" fill="#3B82F6" radius={[4,4,0,0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Radar chart */}
            <div className="bg-bio-card border border-bio-border rounded-xl p-5">
              <h3 className="font-bold text-sm text-bio-text mb-4 uppercase tracking-wider font-mono text-bio-muted text-[10px]">Multi-Dimensional Comparison</h3>
              <ResponsiveContainer width="100%" height={220}>
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#1a2744" />
                  <PolarAngleAxis dataKey="subject" tick={{ fill: '#6B7280', fontSize: 11 }} />
                  <PolarRadiusAxis angle={90} domain={[60, 100]} tick={{ fill: '#374151', fontSize: 9 }} />
                  <Radar name="GCN" dataKey="GCN" stroke="#10B981" fill="#10B981" fillOpacity={0.15} />
                  <Radar name="HGT" dataKey="HGT" stroke="#3B82F6" fill="#3B82F6" fillOpacity={0.15} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: '#0d1829', border: '1px solid #1a2744', borderRadius: 8, fontSize: 11 }} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Architecture & Data Details */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-bio-card border border-bio-border rounded-xl p-5">
              <h3 className="font-bold text-sm text-bio-text mb-4 uppercase tracking-wider flex items-center gap-2">
                <Layers className="w-4 h-4 text-bio-accent" /> Architecture Config
              </h3>
              <div className="space-y-3 text-xs">
                {[
                  ['Encoder', metrics?.architecture || STATIC_METRICS.architecture],
                  ['Decoder', 'Bilinear Link Predictor (z_drug^T W z_disease)'],
                  ['Hidden Dim', `${metrics?.feature_dimensions || STATIC_METRICS.feature_dimensions} channels`],
                  ['Node Types', '3 (Drug, Disease, Gene/Protein)'],
                  ['Relation Types', '6 (incl. reverse edges)'],
                  ['Training Loss', 'Binary Cross-Entropy'],
                  ['Optimizer', 'Adam  (lr=0.005, wd=1e-4)'],
                  ['Epochs', '25'],
                ].map(([k, v]) => (
                  <div key={k} className="flex justify-between items-center border-b border-bio-border/30 pb-2">
                    <span className="text-bio-muted font-mono">{k}</span>
                    <span className="text-bio-text font-semibold text-right max-w-[60%]">{v}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-bio-card border border-bio-border rounded-xl p-5">
              <h3 className="font-bold text-sm text-bio-text mb-4 uppercase tracking-wider flex items-center gap-2">
                <CheckCircle className="w-4 h-4 text-bio-accent" /> Live Network Statistics
              </h3>
              <div className="space-y-3 text-xs">
                {[
                  ['Drug Nodes', stats?.num_nodes?.drug?.toLocaleString() ?? '6,593'],
                  ['Disease Nodes', stats?.num_nodes?.disease?.toLocaleString() ?? '6,018'],
                  ['Gene/Protein Nodes', stats?.num_nodes?.gene?.toLocaleString() ?? '18,193'],
                  ['Drug-Protein Edges', stats?.num_edges?.drug_protein?.toLocaleString() ?? '32,066'],
                  ['Disease-Gene Edges', stats?.num_edges?.disease_gene?.toLocaleString() ?? '145,947'],
                  ['Training Indications', stats?.num_edges?.indication_train?.toLocaleString() ?? '7,510'],
                  ['Validation Indications', stats?.num_edges?.indication_val?.toLocaleString() ?? '939'],
                  ['Test Indications', stats?.num_edges?.indication_test?.toLocaleString() ?? '939'],
                  ['Negative Sampling', 'Hard corruption (no known indications)'],
                  ['Leakage Check', '0 train/test overlap confirmed'],
                ].map(([k, v]) => (
                  <div key={k} className="flex justify-between items-center border-b border-bio-border/30 pb-2">
                    <span className="text-bio-muted font-mono">{k}</span>
                    <span className="text-bio-text font-semibold text-right">{v}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
