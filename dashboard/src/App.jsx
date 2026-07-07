import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Layout from './Layout';
import DiscoveryPage from './pages/DiscoveryPage';
import MetricsPage from './pages/MetricsPage';
import GraphExplorerPage from './pages/GraphExplorerPage';
import LogsPage from './pages/LogsPage';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<DiscoveryPage />} />
          <Route path="metrics" element={<MetricsPage />} />
          <Route path="explorer" element={<GraphExplorerPage />} />
          <Route path="logs" element={<LogsPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
