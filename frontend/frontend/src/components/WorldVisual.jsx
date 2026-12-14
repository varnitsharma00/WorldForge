import React from "react";

export default function WorldVisual() {
  return (
    <div className="world-visual" aria-hidden="true">
      <div className="nebula nebula-one" />
      <div className="nebula nebula-two" />
      <div className="orbit orbit-one"><i /><i /><i /></div>
      <div className="orbit orbit-two"><i /><i /></div>
      <div className="fortress">
        <div className="fortress-glow" />
        <div className="castle-main">
          <div className="castle-roof roof-left" /><div className="castle-roof roof-center" /><div className="castle-roof roof-right" />
          <div className="castle-wall"><span /><span /><span /><span /><span /></div>
          <div className="castle-tower tower-left"><b /></div>
          <div className="castle-tower tower-mid"><b /></div>
          <div className="castle-tower tower-right"><b /></div>
        </div>
        <div className="island-base" />
      </div>
      <div className="crystal-wrap">
        <div className="crystal"><span /><span /><span /><span /><span /><span /></div>
      </div>
      <div className="atom atom-a"><i /><i /><i /><b /></div>
      <div className="atom atom-b"><i /><i /><i /><b /></div>
      <div className="atom atom-c"><i /><i /><i /><b /></div>
      {Array.from({ length: 22 }, (_, i) => <span key={i} className={`spark spark-${i % 7}`} style={{ left: `${(i * 37) % 100}%`, top: `${(i * 19) % 90}%`, animationDelay: `${(i % 9) * -.7}s` }} />)}
    </div>
  );
}