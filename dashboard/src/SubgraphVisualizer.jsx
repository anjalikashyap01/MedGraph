import React, { useState, useEffect, useRef } from 'react';
import { Network, HelpCircle, Activity } from 'lucide-react';

export default function SubgraphVisualizer({ diseaseName, drugName, sharedTargets }) {
  const svgRef = useRef(null);
  const [nodes, setNodes] = useState([]);
  const [links, setLinks] = useState([]);
  const [draggedNode, setDraggedNode] = useState(null);
  const [hoveredNode, setHoveredNode] = useState(null);
  
  // Set dimensions
  const width = 600;
  const height = 300;

  // Initialize nodes and links when selected candidate changes
  useEffect(() => {
    if (!diseaseName || !drugName) return;

    // 1. Create node list
    const newNodes = [
      { id: 'disease', label: diseaseName, type: 'disease', x: 150, y: 150, vx: 0, vy: 0, r: 24 },
      { id: 'drug', label: drugName, type: 'drug', x: 450, y: 150, vx: 0, vy: 0, r: 20 }
    ];

    // Add shared target nodes
    sharedTargets.forEach((target, index) => {
      // Position genes vertically spaced in the middle
      const angle = (index - (sharedTargets.length - 1) / 2) * 0.4;
      const xInit = 300 + Math.sin(angle) * 30;
      const yInit = 150 + (index - (sharedTargets.length - 1) / 2) * 50 + (Math.random() - 0.5) * 10;
      
      newNodes.push({
        id: `gene_${target.id}`,
        label: target.name,
        type: 'gene',
        x: xInit,
        y: yInit,
        vx: 0,
        vy: 0,
        r: 16
      });
    });

    // 2. Create link list
    const newLinks = [];
    sharedTargets.forEach(target => {
      const geneId = `gene_${target.id}`;
      // disease -> gene
      newLinks.push({ source: 'disease', target: geneId });
      // gene -> drug
      newLinks.push({ source: geneId, target: 'drug' });
    });

    setNodes(newNodes);
    setLinks(newLinks);
  }, [diseaseName, drugName, sharedTargets]);

  // Physics Simulation Loop
  useEffect(() => {
    if (nodes.length === 0) return;

    let animationFrameId;
    const kAttract = 0.04;      // Spring strength
    const kRepel = 1200;       // Repulsion strength
    const friction = 0.82;     // Damping
    const gravity = 0.03;      // Force pulling towards center
    const idealLength = 120;   // Rest length of spring

    const tick = () => {
      setNodes(prevNodes => {
        // Create deep copy to update positions
        const nextNodes = prevNodes.map(node => ({ ...node }));
        
        // 1. Repulsion force between all pairs of nodes
        for (let i = 0; i < nextNodes.length; i++) {
          for (let j = i + 1; j < nextNodes.length; j++) {
            const n1 = nextNodes[i];
            const n2 = nextNodes[j];
            
            const dx = n2.x - n1.x;
            const dy = n2.y - n1.y;
            const dist = Math.sqrt(dx * dx + dy * dy) || 1;
            
            // Repel force inversely proportional to distance squared
            const force = kRepel / (dist * dist);
            const fx = (dx / dist) * force;
            const fy = (dy / dist) * force;
            
            if (n1.id !== draggedNode) {
              n1.vx -= fx;
              n1.vy -= fy;
            }
            if (n2.id !== draggedNode) {
              n2.vx += fx;
              n2.vy += fy;
            }
          }
        }

        // 2. Attraction force along links
        links.forEach(link => {
          const sourceNode = nextNodes.find(n => n.id === link.source);
          const targetNode = nextNodes.find(n => n.id === link.target);
          
          if (!sourceNode || !targetNode) return;
          
          const dx = targetNode.x - sourceNode.x;
          const dy = targetNode.y - sourceNode.y;
          const dist = Math.sqrt(dx * dx + dy * dy) || 1;
          
          const delta = dist - idealLength;
          const force = delta * kAttract;
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;
          
          if (sourceNode.id !== draggedNode) {
            sourceNode.vx += fx;
            sourceNode.vy += fy;
          }
          if (targetNode.id !== draggedNode) {
            targetNode.vx -= fx;
            targetNode.vy -= fy;
          }
        });

        // 3. Gravity / Center pull & Update positions
        nextNodes.forEach(node => {
          if (node.id === draggedNode) return;
          
          // Pull to center
          const cx = width / 2;
          const cy = height / 2;
          node.vx += (cx - node.x) * gravity;
          node.vy += (cy - node.y) * gravity;
          
          // Apply friction
          node.vx *= friction;
          node.vy *= friction;
          
          // Update position
          node.x += node.vx;
          node.y += node.vy;
          
          // Boundary constraints
          node.x = Math.max(node.r, Math.min(width - node.r, node.x));
          node.y = Math.max(node.r, Math.min(height - node.r, node.y));
        });

        return nextNodes;
      });

      animationFrameId = requestAnimationFrame(tick);
    };

    animationFrameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(animationFrameId);
  }, [nodes.length, links, draggedNode]);

  // Dragging event handlers
  const handleMouseDown = (e, node) => {
    setDraggedNode(node.id);
  };

  const handleMouseMove = (e) => {
    if (!draggedNode || !svgRef.current) return;
    
    // Get mouse coordinates relative to SVG
    const rect = svgRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    setNodes(prevNodes => 
      prevNodes.map(node => 
        node.id === draggedNode 
          ? { ...node, x: Math.max(node.r, Math.min(width - node.r, x)), y: Math.max(node.r, Math.min(height - node.r, y)), vx: 0, vy: 0 }
          : node
      )
    );
  };

  const handleMouseUp = () => {
    setDraggedNode(null);
  };

  // Find node references to draw links
  const getCoordinates = (nodeId) => {
    const node = nodes.find(n => n.id === nodeId);
    return node ? { x: node.x, y: node.y } : { x: 0, y: 0 };
  };

  return (
    <div className="bg-bio-card border border-bio-border rounded-xl p-6 relative overflow-hidden shadow-2xl">
      {/* Background radial glow */}
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(16,185,129,0.03)_0%,transparent_70%)] pointer-events-none" />
      
      <div className="flex items-center justify-between mb-4 border-b border-bio-border/40 pb-3">
        <div className="flex items-center space-x-2">
          <Network className="w-5 h-5 text-bio-accent" />
          <h3 className="font-semibold text-sm tracking-wide text-bio-text uppercase">
            Explainable Pathway Subgraph
          </h3>
        </div>
        <div className="flex items-center space-x-4 text-xs text-bio-textMuted">
          <span className="flex items-center"><span className="w-2.5 h-2.5 rounded-full bg-bio-disease mr-1.5" />Disease</span>
          <span className="flex items-center"><span className="w-2.5 h-2.5 rounded-full bg-bio-gene mr-1.5" />Target Gene</span>
          <span className="flex items-center"><span className="w-2.5 h-2.5 rounded-full bg-bio-drug mr-1.5" />Drug</span>
        </div>
      </div>

      <div 
        className="w-full bg-bio-dark/50 border border-bio-border/30 rounded-lg relative overflow-hidden cursor-crosshair select-none"
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        {nodes.length === 0 ? (
          <div className="h-[300px] flex flex-col items-center justify-center text-bio-textMuted text-sm">
            <Activity className="w-8 h-8 text-bio-accent/40 animate-pulse mb-2" />
            Select a drug candidate to visualize the pathway
          </div>
        ) : (
          <svg 
            ref={svgRef}
            width="100%" 
            height={height} 
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-auto"
          >
            {/* SVG Filter for neon node glow */}
            <defs>
              <filter id="glow" x="-20%" y="-20%" width="140%" height="140%">
                <feGaussianBlur stdDeviation="4" result="blur" />
                <feComposite in="SourceGraphic" in2="blur" operator="over" />
              </filter>
            </defs>

            {/* Draw Links/Edges */}
            {links.map((link, idx) => {
              const src = getCoordinates(link.source);
              const dst = getCoordinates(link.target);
              return (
                <line
                  key={`link_${idx}`}
                  x1={src.x}
                  y1={src.y}
                  x2={dst.x}
                  y2={dst.y}
                  className="stroke-bio-border/80 stroke-[2] stroke-dasharray-[4]"
                  strokeDasharray="4 4"
                />
              );
            })}

            {/* Draw Nodes */}
            {nodes.map(node => {
              const isHovered = hoveredNode === node.id;
              let fill = '#9CA3AF';
              let glowColor = 'rgba(156, 163, 175, 0.4)';
              
              if (node.type === 'disease') {
                fill = '#F43F5E';
                glowColor = 'rgba(244, 63, 94, 0.35)';
              } else if (node.type === 'drug') {
                fill = '#3B82F6';
                glowColor = 'rgba(59, 130, 246, 0.35)';
              } else if (node.type === 'gene') {
                fill = '#F59E0B';
                glowColor = 'rgba(245, 158, 11, 0.35)';
              }

              return (
                <g 
                  key={node.id}
                  className="transition-transform duration-100 ease-out cursor-grab active:cursor-grabbing"
                  onMouseDown={(e) => handleMouseDown(e, node)}
                  onMouseEnter={() => setHoveredNode(node.id)}
                  onMouseLeave={() => setHoveredNode(null)}
                >
                  {/* Outer glow ring on hover/selection */}
                  {(isHovered || draggedNode === node.id) && (
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r={node.r + 6}
                      fill={glowColor}
                      filter="url(#glow)"
                    />
                  )}

                  {/* Core Node Circle */}
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={node.r}
                    fill={fill}
                    className="stroke-bio-dark stroke-[2] shadow-lg"
                  />
                  
                  {/* Subtle highlight inner circle */}
                  <circle
                    cx={node.x - node.r/4}
                    cy={node.y - node.r/4}
                    r={node.r/4}
                    fill="rgba(255,255,255,0.15)"
                  />

                  {/* Label Text */}
                  <text
                    x={node.x}
                    y={node.y + node.r + 14}
                    textAnchor="middle"
                    className="fill-bio-text text-[10px] font-semibold tracking-wide"
                  >
                    {node.label.length > 18 ? `${node.label.substring(0, 16)}...` : node.label}
                  </text>
                  
                  {/* Hover tooltip for full label */}
                  {isHovered && (
                    <title>{node.label}</title>
                  )}
                </g>
              );
            })}
          </svg>
        )}
      </div>
      
      <div className="flex items-center space-x-1.5 mt-3 text-[11px] text-bio-textMuted justify-end">
        <HelpCircle className="w-3.5 h-3.5 text-bio-accent/80" />
        <span>Click and drag nodes to interact with the physics model.</span>
      </div>
    </div>
  );
}
