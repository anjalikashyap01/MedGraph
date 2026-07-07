import { useState, useRef, useEffect, Fragment } from 'react';
import axios from 'axios';
import {
  Search, Dna, TrendingUp, Loader2, AlertCircle,
  ChevronDown, ChevronUp, ArrowUpDown, Target, Zap, Info, ExternalLink
} from 'lucide-react';
import SubgraphVisualizer from '../SubgraphVisualizer';

export default function DiscoveryPage() {
  const [query, setQuery]               = useState('');
  const [suggestions, setSuggestions]   = useState([]);
  const [loading, setLoading]           = useState(false);
  const [suggestLoading, setSuggestLoading] = useState(false);
  const [result, setResult]             = useState(null);
  const [candidates, setCandidates]     = useState([]);
  const [error, setError]               = useState(null);
  const [selectedDrug, setSelectedDrug] = useState(null);
  const [sortField, setSortField]       = useState('confidence');
  const [sortDir, setSortDir]           = useState('desc');
  const [expandedDrug, setExpandedDrug] = useState(null);
  const [topN, setTopN]                 = useState(10);
  const [showDropdown, setShowDropdown] = useState(false);
  
  const dropdownRef = useRef(null);
  const inputRef = useRef(null);

  // Example queries for quick launch
  const examples = [
    "Alzheimer disease",
    "type 2 diabetes mellitus",
    "Parkinson disease",
    "breast cancer",
    "asthma"
  ];

  // Dynamic Suggestion autocomplete fetcher
  useEffect(() => {
    if (!query.trim() || query.length < 2) {
      setSuggestions([]);
      return;
    }

    const delayDebounceFn = setTimeout(async () => {
      setSuggestLoading(true);
      try {
        const resp = await axios.get('/api/diseases', { params: { q: query } });
        setSuggestions(resp.data);
      } catch (err) {
        console.error("Suggestion error:", err);
      } finally {
        setSuggestLoading(false);
      }
    }, 300); // 300ms debounce

    return () => clearTimeout(delayDebounceFn);
  }, [query]);

  // Click outside dropdown handler
  useEffect(() => {
    function handleClickOutside(event) {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) {
        setShowDropdown(false);
      }
    }
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const handleSearch = async (q = query) => {
    if (!q.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setCandidates([]);
    setSelectedDrug(null);
    setExpandedDrug(null);
    setShowDropdown(false);

    try {
      const resp = await axios.post('/api/predict', { query: q, top_n: topN });
      const apiData = resp.data;
      setResult(apiData);

      const preds = apiData?.data?.predictions || apiData?.data || [];
      const predsArray = Array.isArray(preds) ? preds : [];
      setCandidates(predsArray);
      if (predsArray.length > 0) setSelectedDrug(predsArray[0]);
    } catch (err) {
      const msg = err.response?.data?.detail || err.message;
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleSort = (field) => {
    if (sortField === field) setSortDir(d => d === 'asc' ? 'desc' : 'asc');
    else { setSortField(field); setSortDir('desc'); }
  };

  const sortedCandidates = [...candidates].sort((a, b) => {
    let av = a[sortField] ?? 0;
    let bv = b[sortField] ?? 0;
    if (typeof av === 'string') { av = av.toLowerCase(); bv = bv.toLowerCase(); }
    return sortDir === 'asc' ? (av > bv ? 1 : -1) : (av < bv ? 1 : -1);
  });

  const scoreColor  = (s) => s >= 0.95 ? 'text-bio-accent score-high' : s >= 0.70 ? 'text-yellow-400 score-med' : 'text-bio-muted score-low';
  const scoreBadge  = (s) => s >= 0.95 ? { label: 'HIGH', cls: 'badge-gene' } : s >= 0.70 ? { label: 'MED', cls: 'badge-drug' } : { label: 'LOW', cls: 'text-bio-muted border border-bio-border' };

  const getTargets = (drug) => {
    if (!drug) return [];
    if (drug.shared_targets)  return drug.shared_targets;
    if (drug.pathway_genes)   return drug.pathway_genes;
    if (drug.pathway && typeof drug.pathway === 'string') {
      const matches = drug.pathway.match(/-->\s*(\w+)\s*\|/g) || [];
      return matches.map(m => ({ id: m, name: m.replace(/-->|\||--/g, '').trim() }));
    }
    return [];
  };

  const SortBtn = ({ field, children }) => (
    <button onClick={() => handleSort(field)} className="flex items-center gap-1.5 hover:text-bio-text transition-colors">
      {children} <ArrowUpDown className="w-3 h-3 text-bio-accent/70" />
    </button>
  );

  return (
    <div className="space-y-6 animate-fade-in" ref={dropdownRef}>

      {/* ── Hero search panel ── */}
      <div className="relative overflow-hidden rounded-2xl border border-bio-border bg-bio-card p-8">
        <div className="absolute inset-0 bg-gradient-to-br from-bio-accent/5 via-transparent to-bio-drug/5 pointer-events-none" />
        <div className="relative">
          <div className="flex items-center gap-3 mb-1">
            <Dna className="w-8 h-8 text-bio-accent animate-pulse-slow" />
            <div>
              <h1 className="text-2xl font-bold text-bio-text">Drug Repurposing Discovery</h1>
              <p className="text-bio-muted text-sm">Enter a disease condition — the GNN pipeline will score all 6,593 drugs and return ranked candidates</p>
            </div>
          </div>

          {/* Search row */}
          <div className="flex gap-3 mt-5 relative">
            <div className="relative flex-1">
              <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-bio-muted pointer-events-none" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={e => { setQuery(e.target.value); setShowDropdown(true); }}
                onFocus={() => setShowDropdown(true)}
                placeholder="e.g. Alzheimer disease, type 2 diabetes mellitus, breast cancer..."
                className="w-full pl-12 pr-4 py-3.5 bg-bio-surface border border-bio-border rounded-xl text-bio-text placeholder-bio-muted/50 text-sm focus:outline-none focus:ring-2 focus:ring-bio-accent/50 focus:border-bio-accent transition-all"
              />
              
              {/* Dynamic Dropdown Suggestions */}
              {showDropdown && suggestions.length > 0 && (
                <div className="absolute left-0 right-0 mt-2 max-h-60 overflow-y-auto bg-bio-card border border-bio-border rounded-xl shadow-2xl z-50 divide-y divide-bio-border/30">
                  {suggestions.map(s => (
                    <button
                      key={s.id}
                      onClick={() => { setQuery(s.name); handleSearch(s.name); }}
                      className="w-full text-left px-4 py-3 hover:bg-bio-surface text-xs font-semibold text-bio-text capitalize flex items-center justify-between"
                    >
                      <span>{s.name}</span>
                      <span className="font-mono text-[9px] text-bio-muted">{s.id}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
            <select
              value={topN}
              onChange={e => setTopN(Number(e.target.value))}
              className="px-4 py-3.5 bg-bio-surface border border-bio-border rounded-xl text-bio-text text-sm focus:outline-none focus:ring-2 focus:ring-bio-accent/50"
            >
              {[5,10,15,20].map(n => <option key={n} value={n}>Top {n}</option>)}
            </select>
            <button
              onClick={() => handleSearch()}
              disabled={loading || !query.trim()}
              className="px-6 py-3.5 bg-bio-accent hover:bg-green-400 disabled:opacity-40 disabled:cursor-not-allowed text-bio-bg font-bold text-sm rounded-xl transition-all flex items-center gap-2 shadow-lg shadow-bio-accent/20"
            >
              {loading
                ? <><Loader2 className="w-4 h-4 animate-spin" /> Analyzing...</>
                : <><Zap className="w-4 h-4" /> Discover</>
              }
            </button>
          </div>

          {/* Example chips */}
          <div className="flex flex-wrap items-center gap-2 mt-4">
            <span className="text-xs text-bio-muted font-semibold">Quick search:</span>
            {examples.map(ex => (
              <button
                key={ex}
                onClick={() => { setQuery(ex); handleSearch(ex); }}
                className="text-xs px-3 py-1 rounded-full border border-bio-border text-bio-muted hover:text-bio-text hover:border-bio-accent/50 transition-all capitalize"
              >
                {ex}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ── Error ── */}
      {error && (
        <div className="flex items-start gap-3 p-4 bg-red-950/30 border border-red-800/50 rounded-xl text-sm animate-fade-in">
          <AlertCircle className="w-5 h-5 shrink-0 text-red-400 mt-0.5" />
          <div>
            <div className="font-semibold text-red-400">Analysis Failed</div>
            <div className="text-red-400/80 text-xs mt-1 font-mono">{error}</div>
          </div>
        </div>
      )}

      {/* ── Skeleton loader ── */}
      {loading && (
        <div className="space-y-3 animate-fade-in">
          <div className="flex items-center gap-2 text-bio-muted text-sm">
            <Loader2 className="w-4 h-4 animate-spin text-bio-accent" />
            Running GNN inference across 6,593 drug candidates...
          </div>
          {[...Array(6)].map((_, i) => (
            <div key={i} className="skeleton h-14 rounded-xl" style={{ opacity: 1 - i * 0.14 }} />
          ))}
        </div>
      )}

      {/* ── Validation failed ── */}
      {result?.status === 'validation_failed' && !loading && (
        <div className="bg-bio-card border border-yellow-700/40 rounded-xl p-6 animate-slide-up">
          <div className="flex items-center gap-2 text-yellow-400 font-semibold mb-2">
            <AlertCircle className="w-5 h-5" />
            Disease Not Found in PrimeKG
          </div>
          <p className="text-bio-muted text-sm mb-4">{result.message}</p>
          {result.suggestions?.length > 0 && (
            <>
              <div className="text-xs text-bio-muted font-semibold uppercase tracking-wider mb-2">Did you mean?</div>
              <div className="flex flex-wrap gap-2">
                {result.suggestions.map(s => (
                  <button key={s} onClick={() => { setQuery(s); handleSearch(s); }}
                    className="text-xs px-3 py-1.5 bg-bio-surface border border-bio-border rounded-lg text-bio-text hover:border-bio-accent/60 transition-all capitalize">
                    {s}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
      )}

      {/* ── Results ── */}
      {result?.status === 'success' && !loading && (
        <div className="animate-slide-up space-y-4">
          {/* Summary bar */}
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h2 className="text-lg font-bold text-bio-text flex items-center gap-2">
                <Target className="w-5 h-5 text-bio-accent" />
                {candidates.length} Repurposing Candidates
              </h2>
              <p className="text-xs text-bio-muted mt-0.5">
                for <span className="text-bio-text font-semibold capitalize">{result.disease_name}</span>
                <span className="ml-2 text-bio-accent/80">· Novel predictions only · Known indications excluded</span>
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs font-mono">
              <span className="px-2 py-1 bg-bio-surface border border-bio-border rounded text-bio-muted">
                {result.prediction_time_seconds?.toFixed(2)}s inference
              </span>
              <span className="px-2 py-1 bg-bio-accentDim/30 border border-bio-accent/20 rounded text-bio-accent">
                {result.data?.total_scored_candidates?.toLocaleString()} pairs scored
              </span>
            </div>
          </div>

          {/* Split layout */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">

            {/* ── Candidate table ── */}
            <div className="lg:col-span-7 bg-bio-card border border-bio-border rounded-xl overflow-hidden glow-border">
              <table className="w-full text-xs">
                <thead className="bg-bio-surface border-b border-bio-border">
                  <tr className="text-bio-muted font-semibold uppercase tracking-wider">
                    <th className="text-left px-4 py-3 w-8">#</th>
                    <th className="text-left px-4 py-3"><SortBtn field="drug_name">Drug</SortBtn></th>
                    <th className="text-center px-4 py-3"><SortBtn field="confidence">Confidence</SortBtn></th>
                    <th className="text-center px-4 py-3 hidden sm:table-cell">Tier</th>
                    <th className="text-center px-4 py-3 hidden md:table-cell">Hops</th>
                    <th className="px-2 py-3 w-8" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-bio-border/40">
                  {sortedCandidates.map((drug) => {
                    const isSelected = selectedDrug?.drug_id === drug.drug_id;
                    const isExpanded = expandedDrug === drug.drug_id;
                    const badge = scoreBadge(drug.confidence);
                    return (
                      <Fragment key={drug.drug_id}>
                        <tr
                          key={drug.drug_id}
                          onClick={() => { setSelectedDrug(drug); }}
                          className={`cursor-pointer transition-colors duration-100 group ${
                            isSelected
                              ? 'bg-bio-accent/8 border-l-2 border-l-bio-accent'
                              : 'hover:bg-bio-surface/60'
                          }`}
                        >
                          <td className="px-4 py-3 text-bio-muted font-mono">{drug.rank}</td>
                          <td className="px-4 py-3">
                            <div className="font-bold text-bio-text capitalize group-hover:text-bio-accent transition-colors">
                              {drug.drug_name}
                            </div>
                            <div className="text-[10px] font-mono text-bio-muted">{drug.drug_id}</div>
                          </td>
                          <td className="px-4 py-3 text-center">
                            <span className={`font-mono font-bold text-sm ${scoreColor(drug.confidence)}`}>
                              {(drug.confidence * 100).toFixed(1)}%
                            </span>
                          </td>
                          <td className="px-4 py-3 text-center hidden sm:table-cell">
                            <span className={`text-[10px] font-bold font-mono px-2 py-0.5 rounded ${badge.cls}`}>
                              {badge.label}
                            </span>
                          </td>
                          <td className="px-4 py-3 text-center hidden md:table-cell">
                            <span className="badge-gene text-[10px] font-mono px-2 py-0.5 rounded">
                              {drug.metadata?.path_length_hops ?? '—'}
                            </span>
                          </td>
                          <td className="px-2 py-3">
                            <button
                              onClick={e => { e.stopPropagation(); setExpandedDrug(isExpanded ? null : drug.drug_id); }}
                              className="text-bio-muted hover:text-bio-text transition-colors"
                            >
                              {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                            </button>
                          </td>
                        </tr>

                        {/* Expanded explanation row */}
                        {isExpanded && (
                          <tr key={`exp_${drug.drug_id}`} className="bg-bio-surface/20">
                            <td colSpan={6} className="px-6 py-4 space-y-3">
                              {/* Pathway */}
                              {drug.pathway && drug.pathway !== 'No indirect biological pathway found in graph.' && (
                                <div>
                                  <div className="text-[10px] font-mono text-bio-muted uppercase tracking-wider mb-1 flex items-center gap-1">
                                    <Info className="w-3 h-3 text-bio-accent" /> Biological Pathway
                                  </div>
                                  <div className="font-mono text-[11px] text-bio-text bg-bio-bg/60 border border-bio-border/40 rounded px-3 py-2">
                                    {drug.pathway}
                                  </div>
                                </div>
                              )}
                              {/* Explanation */}
                              {drug.explanation && (
                                <div>
                                  <div className="text-[10px] font-mono text-bio-muted uppercase tracking-wider mb-1">Explanation</div>
                                  <div className="text-[11px] text-bio-muted leading-relaxed">{drug.explanation}</div>
                                </div>
                              )}
                              {/* DrugBank link */}
                              {drug.drug_id && (
                                <a
                                  href={`https://go.drugbank.com/drugs/${drug.drug_id.replace('drug:', '')}`}
                                  target="_blank" rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1.5 text-[11px] text-bio-drug hover:underline"
                                >
                                  <ExternalLink className="w-3 h-3" />
                                  View on DrugBank
                                </a>
                              )}
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* ── Right panel: Subgraph + Summary ── */}
            <div className="lg:col-span-5 space-y-4">
              {selectedDrug ? (
                <>
                  <SubgraphVisualizer
                    diseaseName={result.disease_name}
                    drugName={selectedDrug.drug_name}
                    sharedTargets={getTargets(selectedDrug)}
                  />

                  {/* Candidate details card */}
                  <div className="bg-bio-card border border-bio-border rounded-xl p-4 space-y-3 text-xs">
                    <div className="flex items-center gap-2 font-semibold text-bio-muted uppercase tracking-wider text-[10px] font-mono">
                      <Zap className="w-3.5 h-3.5 text-bio-accent" />
                      Selected Candidate
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      {[
                        ['Drug', selectedDrug.drug_name, 'text-bio-text capitalize'],
                        ['Confidence', `${(selectedDrug.confidence * 100).toFixed(2)}%`, `font-mono font-bold ${scoreColor(selectedDrug.confidence)}`],
                        ['Tier', selectedDrug.confidence_level || scoreBadge(selectedDrug.confidence).label, 'text-bio-text'],
                        ['Path Hops', selectedDrug.metadata?.path_length_hops ?? '—', 'font-mono text-bio-gene font-bold'],
                      ].map(([label, val, cls]) => (
                        <div key={label} className="bg-bio-surface rounded-lg p-2.5">
                          <div className="text-bio-muted text-[10px] uppercase tracking-wider mb-0.5">{label}</div>
                          <div className={`font-semibold text-sm ${cls}`}>{val}</div>
                        </div>
                      ))}
                    </div>
                    {selectedDrug.confidence_justification && (
                      <div className="bg-bio-surface/50 border border-bio-border/30 rounded-lg p-3 text-[11px] text-bio-muted leading-relaxed">
                        {selectedDrug.confidence_justification}
                      </div>
                    )}
                  </div>
                </>
              ) : (
                <div className="bg-bio-card border border-bio-border rounded-xl h-64 flex flex-col items-center justify-center gap-3 text-bio-muted">
                  <TrendingUp className="w-8 h-8 opacity-30" />
                  <span className="text-sm">Click a drug candidate to visualize its pathway</span>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ── Empty state ── */}
      {!result && !loading && !error && (
        <div className="flex flex-col items-center justify-center py-24 text-center animate-fade-in">
          <div className="relative mb-5">
            <div className="absolute inset-0 bg-bio-accent/10 rounded-2xl blur-xl animate-pulse-slow" />
            <div className="relative p-6 bg-bio-card border border-bio-border rounded-2xl">
              <Dna className="w-14 h-14 text-bio-accent/50" />
            </div>
          </div>
          <h3 className="text-bio-text font-bold text-lg">Start a Discovery Query</h3>
          <p className="text-bio-muted text-sm mt-1 max-w-sm">
            Type a disease name above and press <span className="text-bio-accent font-semibold">Discover</span>. The GNN will score all 6,593 drugs and return the highest-confidence repurposing candidates.
          </p>
        </div>
      )}
    </div>
  );
}
