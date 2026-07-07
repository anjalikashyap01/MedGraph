import { Outlet, NavLink, useLocation } from 'react-router-dom';
import { Dna, BarChart3, Network, Terminal, Activity } from 'lucide-react';

const navItems = [
  { to: '/',        icon: Activity,   label: 'Discovery'     },
  { to: '/metrics', icon: BarChart3,  label: 'Model Metrics' },
  { to: '/explorer',icon: Network,    label: 'Graph Explorer'},
  { to: '/logs',    icon: Terminal,   label: 'System Logs'   },
];

export default function Layout() {
  return (
    <div className="min-h-screen flex flex-col bg-bio-bg bg-grid-pattern">
      {/* Topbar */}
      <header className="sticky top-0 z-50 border-b border-bio-border bg-bio-surface/80 backdrop-blur-xl">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          {/* Logo */}
          <div className="flex items-center gap-3">
            <div className="relative">
              <div className="absolute inset-0 bg-bio-accent/20 rounded-xl blur-md animate-pulse-slow" />
              <div className="relative p-2 bg-bio-accentDim/60 border border-bio-accent/30 rounded-xl">
                <Dna className="w-6 h-6 text-bio-accent" />
              </div>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-lg font-bold text-bio-text tracking-tight">MedGraph</span>
                <span className="text-[10px] font-mono px-1.5 py-0.5 bg-bio-accent/10 text-bio-accent border border-bio-accent/20 rounded">v2.0</span>
              </div>
              <div className="text-[10px] font-mono text-bio-muted tracking-widest">DRUG REPURPOSING INTELLIGENCE</div>
            </div>
          </div>

          {/* Navigation */}
          <nav className="flex items-center gap-1">
            {navItems.map(({ to, icon: Icon, label }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                className={({ isActive }) =>
                  `flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold tracking-wide transition-all duration-200 ${
                    isActive
                      ? 'bg-bio-accent text-bio-bg shadow-lg shadow-bio-accent/25'
                      : 'text-bio-muted hover:text-bio-text hover:bg-bio-card'
                  }`
                }
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </NavLink>
            ))}
          </nav>

          {/* Status indicator */}
          <div className="flex items-center gap-2 text-[11px] font-mono">
            <span className="flex gap-1 items-center">
              <span className="w-1.5 h-1.5 rounded-full bg-bio-accent dot-anim" />
              <span className="w-1.5 h-1.5 rounded-full bg-bio-accent dot-anim" />
              <span className="w-1.5 h-1.5 rounded-full bg-bio-accent dot-anim" />
            </span>
            <span className="text-bio-muted">API ONLINE</span>
          </div>
        </div>
      </header>

      {/* Page content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        <Outlet />
      </main>

      <footer className="border-t border-bio-border bg-bio-surface/40 py-4 text-center text-[10px] font-mono text-bio-muted tracking-widest">
        MEDGRAPH © 2026 · PRIMEKG × GNN DRUG REPURPOSING INTELLIGENCE · KAGGLE CAPSTONE
      </footer>
    </div>
  );
}
