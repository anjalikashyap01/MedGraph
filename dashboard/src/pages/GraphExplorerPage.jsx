import { useState } from 'react';
import axios from 'axios';
import { Network, Search, Loader2, AlertCircle } from 'lucide-react';
import SubgraphVisualizer from '../SubgraphVisualizer';

export default function GraphExplorerPage() {
  const [disease, setDisease] = useState('');
  const [limit, setLimit] = useState(15);
  const [loading, setLoading] = useState(false);
  const [graphData, setGraphData] = useState(null);
  const [error, setError] = useState(null);

  const explore = async () => {
    if (!disease.trim()) return;
    setLoading(true);
    setError(null);
    setGraphData(null);
    try {
      const resp = await axios.get('/api/graph', { params: { disease_name: disease, limit } });
      setGraphData(resp.data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setLoading(false);
    }
  };

  // Convert graph API response to SubgraphVisualizer format
  const buildVizData = () => {
    if (!graphData) return { drugs: [], genes: [] };
    const drugs = graphData.nodes.filter(n => n.type === 'drug').map(n => ({ id: n.id, name: n.label }));
    const genes  = graphData.nodes.filter(n => n.type === 'gene/protein').map(n => ({ id: n.id, name: n.label }));
    return { drugs, genes };
  };

  const { drugs, genes } = buildVizData();

  return (
    <div className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-bio-text flex items-center gap-3">
          <Network className="w-7 h-7 text-bio-accent" />
          Graph Explorer
        </h1>
        <p className="text-bio-muted text-sm mt-1">Explore the local biological neighborhood of any disease node in PrimeKG</p>
      </div>

      {/* Search controls */}
      <div className="bg-bio-card border border-bio-border rounded-xl p-5">
        <div className="flex gap-3">
          <div className="relative flex-1">
            <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4.5 h-4.5 text-bio-muted" />
            <input
              type="text"
              value={disease}
              onChange={e => setDisease(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && explore()}
              placeholder="Enter exact disease name (e.g. Alzheimer disease)"
              className="w-full pl-10 pr-4 py-3 bg-bio-surface border border-bio-border rounded-xl text-bio-text placeholder-bio-muted/60 text-sm focus:outline-none focus:ring-2 focus:ring-bio-accent/50"
            />
          </div>
          <select
            value={limit}
            onChange={e => setLimit(Number(e.target.value))}
            className="px-4 py-3 bg-bio-surface border border-bio-border rounded-xl text-bio-text text-sm focus:outline-none focus:ring-2 focus:ring-bio-accent/50"
          >
            {[5,10,15,20,30,50].map(n => <option key={n} value={n}>{n} neighbors</option>)}
          </select>
          <button
            onClick={explore}
            disabled={loading || !disease.trim()}
            className="px-6 py-3 bg-bio-accent hover:bg-green-400 disabled:opacity-40 text-bio-bg font-bold text-sm rounded-xl transition-all flex items-center gap-2"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Network className="w-4 h-4" />}
            Explore
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-start gap-3 p-4 bg-red-950/30 border border-red-800/50 rounded-xl text-sm text-red-400">
          <AlertCircle className="w-5 h-5 shrink-0" />
          {error}
        </div>
      )}

      {loading && <div className="skeleton h-80 rounded-xl" />}

      {graphData && !loading && (
        <div className="space-y-4 animate-slide-up">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-bold text-bio-text">{graphData.anchor_disease}</h2>
              <p className="text-xs text-bio-muted font-mono">{graphData.anchor_id}</p>
            </div>
            <div className="flex gap-4 text-xs font-mono">
              <span className="badge-disease px-2 py-1 rounded">{graphData.nodes.filter(n=>n.type==='disease').length} diseases</span>
              <span className="badge-drug px-2 py-1 rounded">{drugs.length} drugs</span>
              <span className="badge-gene px-2 py-1 rounded">{genes.length} genes</span>
            </div>
          </div>

          {/* Interactive Visualizer - pass disease as first shared target anchor */}
          <SubgraphVisualizer
            diseaseName={graphData.anchor_disease}
            drugName={drugs[0]?.name || 'Top Drug'}
            sharedTargets={genes.slice(0, 12)}
          />

          {/* Neighbor table */}
          <div className="bg-bio-card border border-bio-border rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-bio-border text-xs font-semibold text-bio-muted uppercase tracking-wider">
              All Neighbor Nodes ({graphData.nodes.length - 1})
            </div>
            <div className="overflow-x-auto max-h-72 overflow-y-auto">
              <table className="w-full text-xs">
                <thead className="bg-bio-surface sticky top-0">
                  <tr className="text-bio-muted font-semibold">
                    <th className="text-left px-4 py-2.5">Name</th>
                    <th className="text-left px-4 py-2.5">Type</th>
                    <th className="text-left px-4 py-2.5 font-mono">ID</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-bio-border/40">
                  {graphData.nodes.filter(n => n.id !== graphData.anchor_id).map(n => (
                    <tr key={n.id} className="hover:bg-bio-surface/50">
                      <td className="px-4 py-2.5 text-bio-text capitalize font-semibold">{n.label}</td>
                      <td className="px-4 py-2.5">
                        <span className={`text-[10px] px-2 py-0.5 rounded font-mono ${
                          n.type === 'drug' ? 'badge-drug' : n.type === 'disease' ? 'badge-disease' : 'badge-gene'
                        }`}>{n.type}</span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-bio-muted">{n.id}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {!graphData && !loading && !error && (
        <div className="flex flex-col items-center justify-center py-20 text-center">
          <Network className="w-16 h-16 text-bio-accent/20 mb-4" />
          <p className="text-bio-muted text-sm">Enter a disease name to explore its graph neighborhood</p>
        </div>
      )}
    </div>
  );
}
