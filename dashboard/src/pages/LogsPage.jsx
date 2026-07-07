import { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import { Terminal, RefreshCw, Loader2, AlertCircle } from 'lucide-react';

export default function LogsPage() {
  const [logs, setLogs] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [lines, setLines] = useState(100);
  const [autoRefresh, setAutoRefresh] = useState(false);
  const bottomRef = useRef(null);
  const intervalRef = useRef(null);

  const fetchLogs = async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await axios.get('/api/logs', { params: { lines } });
      setLogs(resp.data.logs || '');
      setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: 'smooth' }), 100);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchLogs(); }, []);

  useEffect(() => {
    if (autoRefresh) {
      intervalRef.current = setInterval(fetchLogs, 5000);
    } else {
      clearInterval(intervalRef.current);
    }
    return () => clearInterval(intervalRef.current);
  }, [autoRefresh, lines]);

  const colorLine = (line) => {
    if (line.includes('[ERROR]') || line.includes('ERROR')) return 'text-red-400';
    if (line.includes('[WARNING]') || line.includes('WARN'))  return 'text-yellow-400';
    if (line.includes('[INFO]') || line.includes('INFO'))     return 'text-bio-accent';
    if (line.includes('SUCCESS') || line.includes('✓'))       return 'text-green-400';
    return 'text-bio-muted';
  };

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-bio-text flex items-center gap-3">
            <Terminal className="w-7 h-7 text-bio-accent" />
            System Logs
          </h1>
          <p className="text-bio-muted text-sm mt-1">Live streaming logs from the AI Medical Research Agent</p>
        </div>

        <div className="flex items-center gap-3">
          <select
            value={lines}
            onChange={e => setLines(Number(e.target.value))}
            className="px-3 py-2 bg-bio-surface border border-bio-border rounded-lg text-bio-text text-xs focus:outline-none focus:ring-2 focus:ring-bio-accent/50"
          >
            {[50, 100, 200, 500].map(n => <option key={n} value={n}>Last {n} lines</option>)}
          </select>

          <label className="flex items-center gap-2 cursor-pointer text-xs text-bio-muted">
            <div
              onClick={() => setAutoRefresh(a => !a)}
              className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${autoRefresh ? 'bg-bio-accent' : 'bg-bio-border'}`}
            >
              <span className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow transform transition-transform ${autoRefresh ? 'translate-x-4' : 'translate-x-0.5'}`} />
            </div>
            Auto-refresh
          </label>

          <button
            onClick={fetchLogs}
            disabled={loading}
            className="flex items-center gap-2 px-4 py-2 bg-bio-card border border-bio-border rounded-lg text-bio-text text-xs hover:border-bio-accent/50 transition-all"
          >
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-start gap-3 p-4 bg-red-950/30 border border-red-800/50 rounded-xl text-sm text-red-400">
          <AlertCircle className="w-5 h-5 shrink-0" />
          {error}
        </div>
      )}

      <div className="bg-bio-card border border-bio-border rounded-xl overflow-hidden">
        <div className="flex items-center justify-between px-4 py-2.5 bg-bio-surface border-b border-bio-border">
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full ${autoRefresh ? 'bg-bio-accent animate-pulse' : 'bg-bio-muted'}`} />
            <span className="text-xs font-mono text-bio-muted">logs/agent.log</span>
          </div>
          <span className="text-[10px] font-mono text-bio-muted">{logs.split('\n').length} lines</span>
        </div>

        <div className="font-mono text-xs overflow-auto max-h-[600px] p-4 space-y-0.5 bg-bio-bg/50">
          {loading && !logs ? (
            <div className="text-bio-muted animate-pulse">Loading logs...</div>
          ) : logs ? (
            <>
              {logs.split('\n').map((line, i) => (
                <div key={i} className={`leading-5 ${colorLine(line)}`}>
                  {line || '\u00a0'}
                </div>
              ))}
              <div ref={bottomRef} />
            </>
          ) : (
            <div className="text-bio-muted">No logs available yet. Run a discovery query to generate logs.</div>
          )}
        </div>
      </div>
    </div>
  );
}
