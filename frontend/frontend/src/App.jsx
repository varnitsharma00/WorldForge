import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, Aperture, ArrowDownToLine, ArrowUpRight, AudioLines, Bookmark, Check,
  ChevronDown, CircleHelp, Clapperboard, Clock3, CloudUpload, Command, Compass,
  Cpu, FileText, Film, FolderOpen, Gamepad2, Gauge, Globe2, Heart, ImagePlus, Layers3,
  LoaderCircle, Menu, Mic, MoreHorizontal, Play, Plus, Radio, RotateCcw, Search,
  Send, Settings2, Share2, Sparkles, Square, Upload, Video, WandSparkles, Wifi,
  X, Zap
} from "lucide-react";
import WorldVisual from "./components/WorldVisual";
import { startGeneration, getGeneration, getHistory } from "./services/api";
import { WorldForgeWebRTC } from "./services/webrtc";
import { useKeyboardControls } from "./hooks/useKeyboardControls";

const MODES = ["Text to Video", "Image to Video", "Video to Video"];
const ACTIONS = ["Move Forward", "Run", "Fly", "Rotate", "Zoom", "Custom"];
const STYLES = ["Cinematic", "Anime", "Realistic", "3D World", "Fantasy", "Cyberpunk"];
const DEFAULT_SETTINGS = {
  mode: MODES[0],
  style: STYLES[0],
  action: ACTIONS[0],
  keyboardControls: true
};
const SETTINGS_KEY = "worldforge-settings";
const FAVORITES_KEY = "worldforge-favorites";
const demoCreations = [
  { title: "Floating Kingdom", type: "Fantasy", image: "https://images.unsplash.com/photo-1518709268805-4e9042af9f23?w=500&q=85" },
  { title: "Neon District", type: "Cyberpunk", image: "https://images.unsplash.com/photo-1519608487953-e999c86e7455?w=500&q=85" },
  { title: "Mountain Escape", type: "Cinematic", image: "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=500&q=85" },
  { title: "Dream Valley", type: "Fantasy", image: "https://images.unsplash.com/photo-1470770841072-f978cf4d019e?w=500&q=85" }
];

function readStoredValue(key, fallback, isValid) {
  try {
    const stored = window.localStorage.getItem(key);
    if (stored === null) return { value: fallback, error: "" };
    const value = JSON.parse(stored);
    if (!isValid(value)) throw new Error("Saved data has an invalid format.");
    return { value, error: "" };
  } catch (reason) {
    return { value: fallback, error: `Could not load saved ${key.replace("worldforge-", "")}: ${reason.message}` };
  }
}

function normalizeCreation(item, index = 0) {
  return {
    ...item,
    title: item.title || item.name || `Creation ${index + 1}`,
    type: item.type || item.style || "Creation",
    image: item.image || item.thumbnailUrl || demoCreations[index % demoCreations.length].image,
    videoUrl: item.videoUrl || item.outputUrl || ""
  };
}

function creationId(item) {
  return String(item.id || item.jobId || item.videoUrl || `${item.title}|${item.image}`);
}

function CreationGrid({ items, favorites, onToggleFavorite, onSelect, emptyMessage }) {
  if (!items.length) return <div className="collection-empty"><Sparkles size={22}/><p>{emptyMessage}</p></div>;
  return (
    <div className="creation-grid">
      {items.map((item, index) => {
        const id = creationId(item);
        const isFavorite = favorites.includes(id);
        return (
          <article className="creation-card" key={`${id}-${index}`}>
            <button className="creation-open" type="button" onClick={() => onSelect(item)}>
              <img src={item.image} alt={`${item.title} world`} />
              <span className="creation-play"><Play size={16} fill="currentColor"/></span>
              <span className="creation-copy"><strong>{item.title}</strong><small>{item.type}</small></span>
            </button>
            <button
              className={`favorite-toggle ${isFavorite ? "is-favorite" : ""}`}
              type="button"
              aria-label={isFavorite ? `Remove ${item.title} from favorites` : `Add ${item.title} to favorites`}
              aria-pressed={isFavorite}
              onClick={() => onToggleFavorite(item)}
            >
              <Heart size={17} fill={isFavorite ? "currentColor" : "none"}/>
            </button>
          </article>
        );
      })}
    </div>
  );
}

function App() {
  const [storedValues] = useState(() => ({
    settings: readStoredValue(SETTINGS_KEY, DEFAULT_SETTINGS, value =>
      value && MODES.includes(value.mode) && STYLES.includes(value.style) &&
      ACTIONS.slice(0, -1).includes(value.action) && typeof value.keyboardControls === "boolean"
    ),
    favorites: readStoredValue(FAVORITES_KEY, [], value =>
      Array.isArray(value) && value.every(item => typeof item === "string")
    )
  }));
  const [mode, setMode] = useState(storedValues.settings.value.mode);
  const [prompt, setPrompt] = useState("");
  const [action, setAction] = useState(storedValues.settings.value.action);
  const [style, setStyle] = useState(storedValues.settings.value.style);
  const [files, setFiles] = useState([]);
  const [job, setJob] = useState(null);
  const [progress, setProgress] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState(demoCreations);
  const [historyError, setHistoryError] = useState("");
  const [query, setQuery] = useState("");
  const [exploreType, setExploreType] = useState("All");
  const [settings, setSettings] = useState(storedValues.settings.value);
  const [favorites, setFavorites] = useState(storedValues.favorites.value);
  const [persistenceError, setPersistenceError] = useState(
    [storedValues.settings.error, storedValues.favorites.error].filter(Boolean).join(" ")
  );
  const [webrtcState, setWebrtcState] = useState("disconnected");
  const [latency, setLatency] = useState(null);
  const [fps, setFps] = useState(null);
  const [activeNav, setActiveNav] = useState("Home");
  const [toast, setToast] = useState("");
  const [customAction, setCustomAction] = useState("");
  const fileInput = useRef(null);
  const localVideo = useRef(null);
  const remoteVideo = useRef(null);
  const rtc = useRef(null);
  const pressed = useKeyboardControls(settings.keyboardControls);

  const controlLabel = useMemo(() => ["w", "a", "s", "d"].filter(k => pressed.includes(k)).map(k => k.toUpperCase()), [pressed]);
  const previewCreation = job ? normalizeCreation({
    ...job,
    title: prompt.slice(0, 28) || "New creation",
    image: job.thumbnailUrl || demoCreations[0].image
  }) : null;
  const previewIsFavorite = Boolean(previewCreation && favorites.includes(creationId(previewCreation)));

  useEffect(() => {
    try {
      window.localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    } catch (reason) {
      setPersistenceError(`Could not save settings: ${reason.message}`);
    }
  }, [settings]);

  useEffect(() => {
    try {
      window.localStorage.setItem(FAVORITES_KEY, JSON.stringify(favorites));
    } catch (reason) {
      setPersistenceError(`Could not save favorites: ${reason.message}`);
    }
  }, [favorites]);

  // Forward movement input to the signaling socket when a WebRTC session is active.
  useEffect(() => {
    rtc.current?.sendControls(pressed.map(key => key.toUpperCase()));
  }, [pressed]);

  useEffect(() => {
    getHistory().then(data => {
      if (Array.isArray(data)) setHistory(data.map(normalizeCreation));
      else if (Array.isArray(data?.items)) setHistory(data.items.map(normalizeCreation));
      setHistoryError("");
    }).catch(reason => {
      setHistoryError(`Could not load history from the backend: ${reason.message}`);
    });
  }, []);

  useEffect(() => {
    if (!job?.jobId || job.status === "completed" || job.status === "failed") return;
    let cancelled = false;
    const poll = async () => {
      try {
        const result = await getGeneration(job.jobId);
        if (cancelled) return;
        setJob(result);
        if (typeof result.progress === "number") setProgress(result.progress);
        if (typeof result.fps === "number") setFps(result.fps);
        if (typeof result.latencyMs === "number") setLatency(result.latencyMs);
        if (result.status === "completed") {
          setBusy(false);
          setToast("Your world is ready.");
          setHistory(current => [normalizeCreation({ title: prompt.slice(0, 28) || "New creation", type: style, image: result.thumbnailUrl || demoCreations[0].image, videoUrl: result.videoUrl, jobId: result.jobId }), ...current]);
        }
        if (result.status === "failed") { setBusy(false); setError(result.error || "Generation failed."); }
      } catch (e) {
        if (!cancelled) { setBusy(false); setError(`Could not check generation status: ${e.message}`); }
      }
    };
    const timer = setInterval(poll, 2500);
    return () => { cancelled = true; clearInterval(timer); };
  }, [job?.jobId, job?.status, prompt, style]);

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(""), 3000);
    return () => clearTimeout(timer);
  }, [toast]);

  const addFiles = (list) => {
    const accepted = Array.from(list || []);
    setFiles(current => [...current, ...accepted].slice(0, 8));
  };

  const generate = async () => {
    setError("");
    if (!prompt.trim() && files.length === 0) { setError("Add a prompt or upload a reference file first."); return; }
    setBusy(true); setProgress(0); setJob(null);
    try {
      const result = await startGeneration({
        prompt, mode, action: action === "Custom" ? customAction : action, style, files
      });
      setJob(result);
      if (typeof result.progress === "number") setProgress(result.progress);
      if (result.status === "completed") setBusy(false);
    } catch (e) {
      setBusy(false);
      setError(`Backend connection: ${e.message}. Check VITE_API_BASE_URL and the API endpoint with your backend teammate.`);
    }
  };

  const connectWebRTC = async () => {
    setError("");
    try {
      rtc.current?.disconnect();
      rtc.current = new WorldForgeWebRTC({
        onState: setWebrtcState,
        onStats: ({ latencyMs }) => { if (latencyMs != null) setLatency(latencyMs); },
        onRemoteStream: stream => {
          if (remoteVideo.current) { remoteVideo.current.srcObject = stream; remoteVideo.current.play().catch(() => {}); }
        }
      });
      await rtc.current.connect(localVideo.current);
    } catch (e) {
      setWebrtcState("disconnected");
      setError(e.message);
    }
  };

  const disconnectWebRTC = () => { rtc.current?.disconnect(); setWebrtcState("disconnected"); };
  const videoUrl = job?.videoUrl || job?.outputUrl || "";
  const live = ["connected", "completed"].includes(webrtcState);
  const allCreations = useMemo(() => {
    const seen = new Set();
    return history.map(normalizeCreation).filter(item => {
      const id = creationId(item);
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    });
  }, [history]);
  const searchResults = allCreations.filter(item =>
    `${item.title} ${item.type}`.toLowerCase().includes(query.trim().toLowerCase())
  );
  const exploredCreations = searchResults.filter(item =>
    exploreType === "All" || item.type.toLowerCase() === exploreType.toLowerCase()
  );
  const favoriteCreations = searchResults.filter(item => favorites.includes(creationId(item)));

  const toggleFavorite = (item) => {
    const id = creationId(item);
    const wasFavorite = favorites.includes(id);
    setFavorites(current => wasFavorite ? current.filter(value => value !== id) : [...current, id]);
    setToast(wasFavorite ? "Removed from favorites." : "Added to favorites.");
  };

  const selectCreation = (item) => {
    if (!item.videoUrl) {
      setToast("This sample has no generated video to preview.");
      return;
    }
    setJob({ status: "completed", videoUrl: item.videoUrl, outputUrl: item.videoUrl });
    setActiveNav("Home");
  };

  const saveSettings = (event) => {
    event.preventDefault();
    setMode(settings.mode);
    setStyle(settings.style);
    setAction(settings.action);
    setPersistenceError("");
    setToast("Settings saved on this device.");
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><Play size={22} fill="currentColor" /></div><div><strong>World<span>Forge</span></strong><small>CREATE · IMAGINE · GENERATE</small></div></div>
        <nav className="nav-list">
          {[["Home", Globe2], ["Explore", Compass], ["History", Clock3], ["Favorites", Bookmark], ["Settings", Settings2]].map(([name, Icon]) =>
            <button key={name} type="button" aria-current={activeNav === name ? "page" : undefined} className={`nav-item ${activeNav === name ? "active" : ""}`} onClick={() => setActiveNav(name)}><Icon size={18} />{name}</button>
          )}
        </nav>
        <div className="sidebar-card"><div className="mini-cube"><div /></div><strong>Your imagination,<br/>without limits.</strong><p>Shape new worlds with AI-powered creation.</p><button type="button" onClick={() => setActiveNav("Explore")}>Explore studio <ArrowUpRight size={14}/></button></div>
        <div className="sidebar-bottom"><span className="status-dot" /> Workspace ready <small>WorldForge v1.0</small></div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <search className="searchbox"><Search size={17}/><input type="search" aria-label="Search creations" value={query} onChange={event => setQuery(event.target.value)} onKeyDown={event => { if (event.key === "Enter" && !event.nativeEvent.isComposing && query.trim()) setActiveNav("Explore"); }} placeholder="Search creations..."/><kbd>⌘ K</kbd></search>
          <div className="top-actions"><span className="workspace-pill"><Sparkles size={14}/> AI STUDIO</span><button className="icon-button" title="Help"><CircleHelp size={18}/></button><div className="avatar">W</div></div>
        </header>

        {activeNav === "Home" && <section className="hero">
          <WorldVisual />
          <div className="hero-copy"><div className="eyebrow"><span className="eyebrow-line"/> YOUR CREATIVE UNIVERSE</div><h1>Bring your <span>imagination</span><br/>to life.</h1><p>Build, explore and generate interactive worlds with AI.</p></div>
          <div className="hero-cube"><div className="hero-cube-inner"><span/><span/><span/><span/><span/><span/></div></div>
          <div className="hero-orbit"><i/><i/><i/></div>
        </section>}

        {activeNav === "Home" && <div className="workspace-grid">
          <section className="panel creator-panel">
            <div className="panel-top"><div className="panel-title"><div className="title-icon"><WandSparkles size={17}/></div><div><h2>Creation studio</h2><p>Describe a world. Shape what happens next.</p></div></div><span className="beta-pill">BETA</span></div>
            <div className="mode-tabs">{MODES.map((m, i) => <button key={m} className={mode === m ? "selected" : ""} onClick={() => setMode(m)}>{i === 0 ? <Sparkles/> : i === 1 ? <ImagePlus/> : <Film/>}{m}</button>)}</div>
            <div className="field-heading"><span><Sparkles size={15}/> Describe your scene</span><small>{prompt.length}/5000</small></div>
            <textarea className="prompt-input" maxLength={5000} value={prompt} onChange={e => setPrompt(e.target.value)} placeholder="A floating fortress above a sea of clouds, glowing rivers of light, tiny stars orbiting the towers..."/>
            <div className="upload-row">
              <button className="upload-zone" onClick={() => fileInput.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); addFiles(e.dataTransfer.files); }}>
                <CloudUpload size={27}/><strong>Drop files or <span>browse</span></strong><small>Images, videos and documents · up to 8 files</small>
              </button>
              <input ref={fileInput} type="file" hidden multiple accept="image/*,video/*,.pdf,.txt,.doc,.docx" onChange={e => addFiles(e.target.files)}/>
              <div className="upload-hint"><FileText size={20}/><span>Reference files<br/><small>PNG, JPG, MP4, PDF</small></span></div>
            </div>
            {files.length > 0 && <div className="file-chips">{files.map((file, i) => <span key={`${file.name}-${i}`}><FileText size={13}/>{file.name}<button onClick={() => setFiles(current => current.filter((_, index) => index !== i))}><X size={13}/></button></span>)}</div>}

            <div className="option-block">
              <div className="section-label"><Zap size={16}/> Choose action <small>OPTIONAL</small></div>
              <div className="choice-row">{ACTIONS.map((item, i) => <button key={item} className={`choice ${action === item ? "chosen" : ""}`} onClick={() => setAction(item)}>{item === "Move Forward" ? <ArrowUpRight/> : item === "Run" ? <Activity/> : item === "Fly" ? <AudioLines/> : item === "Rotate" ? <RotateCcw/> : item === "Zoom" ? <Search/> : <Settings2/>}{item}</button>)}</div>
              {action === "Custom" && <input className="custom-action" value={customAction} onChange={e => setCustomAction(e.target.value)} placeholder="Describe a custom action..."/>}
            </div>

            <div className="option-block style-block">
              <div className="section-label"><Aperture size={16}/> Choose visual style</div>
              <div className="style-grid">{STYLES.map((item, i) => <button key={item} className={`style-card style-${i} ${style === item ? "style-selected" : ""}`} onClick={() => setStyle(item)}><span className="style-art"/><b>{item}</b>{style === item && <span className="style-check"><Check size={12}/></span>}</button>)}</div>
            </div>

            <div className="control-row">
              <div className="control-card">
                <div className="control-card-head"><span><Gamepad2 size={16}/> World movement</span><small className={controlLabel.length ? "live-text" : ""}>{controlLabel.length ? "INPUT ACTIVE" : "KEYBOARD READY"}</small></div>
                <div className="keypad"><span/><kbd className={pressed.includes("w") ? "key-down" : ""}>W</kbd><span/><kbd className={pressed.includes("a") ? "key-down" : ""}>A</kbd><kbd className={pressed.includes("s") ? "key-down" : ""}>S</kbd><kbd className={pressed.includes("d") ? "key-down" : ""}>D</kbd></div>
                <p>Use W / A / S / D to move in the generated world.</p>
              </div>
              <div className="control-card webrtc-card">
                <div className="control-card-head"><span><Radio size={16}/> WebRTC live session</span><small className={live ? "live-text" : ""}>{webrtcState.toUpperCase()}</small></div>
                <div className="webrtc-action"><div className="mic-orb"><Mic size={18}/></div>{webrtcState === "disconnected" ? <button className="connect-button" onClick={connectWebRTC}><Video size={17}/> Connect live</button> : <button className="disconnect-button" onClick={disconnectWebRTC}><Square size={14} fill="currentColor"/> Disconnect</button>}</div>
                <video ref={localVideo} className="local-video" playsInline autoPlay muted />
              </div>
            </div>

            <div className="generate-row"><button className="subtle-button" onClick={() => {setPrompt("");setFiles([]);setError("");setProgress(0);}}><RotateCcw size={15}/> Reset</button><button className="generate-button" disabled={busy} onClick={generate}>{busy ? <LoaderCircle className="spin" size={17}/> : <Sparkles size={17}/>}{busy ? "Generating..." : "Generate world"}<ArrowUpRight size={16}/></button></div>
            {error && <div className="error-banner"><CircleHelp size={15}/>{error}</div>}
          </section>

          <section className="right-column">
            <div className="panel preview-panel">
              <div className="preview-header"><div><span className="live-indicator"/> <strong>{videoUrl ? "GENERATED OUTPUT" : "WORLD PREVIEW"}</strong></div><div className="metrics"><span><Gauge size={14}/> FPS: {fps ?? "—"}</span><span><Wifi size={14}/> {latency != null ? `${latency} ms` : "Latency: —"}</span></div></div>
              <div className="video-stage">
                {videoUrl ? <video ref={remoteVideo} src={videoUrl} controls playsInline className="output-video"/> : <><div className="preview-art"><div className="preview-moon"/><div className="preview-mountains mountain-back"/><div className="preview-mountains mountain-front"/><div className="preview-castle"><i/><i/><i/><b/></div><div className="preview-person"/></div><div className="preview-empty"><div className="preview-play"><Play fill="currentColor" size={22}/></div><strong>Your world appears here</strong><small>Generate a scene to see the result</small></div></>}
                <div className="preview-badges"><span><span className="status-dot"/> {live ? "LIVE" : "PREVIEW"}</span><span>HD · 16:9</span></div>
                <div className="preview-crosshair">+</div>
                <div className="preview-keys"><kbd>W</kbd><div><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd></div></div>
              </div>
              <div className="preview-actions"><button className="action-button" type="button" onClick={() => videoUrl ? window.open(videoUrl, "_blank", "noopener,noreferrer") : setToast("A generated video will be available here.")}><ArrowDownToLine size={16}/> Download</button><button className="action-button" type="button" onClick={() => videoUrl ? navigator.clipboard?.writeText(videoUrl).then(() => setToast("Video URL copied.")).catch(() => setError("Could not copy the video URL.")) : setToast("Generate a video before sharing.")}><Share2 size={16}/> Share</button><button className={`action-button icon-only ${previewIsFavorite ? "is-favorite" : ""}`} type="button" aria-label="Save preview to favorites" aria-pressed={previewIsFavorite} onClick={() => {
                if (!videoUrl) { setToast("Generate a video before saving it."); return; }
                toggleFavorite(previewCreation);
              }}><Bookmark size={16}/></button></div>
            </div>

            <div className="panel progress-panel"><div className="progress-head"><span><Activity size={16}/> Generation status</span><b>{busy ? `${progress}%` : job?.status === "completed" ? "100%" : "READY"}</b></div><div className="progress-track"><div style={{width: `${busy ? progress : job?.status === "completed" ? 100 : 0}%`}}/></div><p>{busy ? "Your world is being rendered. This may take a few moments." : job?.status === "completed" ? "Your generated world is ready to preview." : "Your workspace is ready for a new creation."}</p></div>

            <div className="panel history-panel"><div className="history-head"><div><h3><Clock3 size={16}/> Recent creations</h3><p>Your creative journey</p></div><button type="button" onClick={() => setActiveNav("History")}>View all <ArrowUpRight size={14}/></button></div><div className="history-grid">{history.slice(0, 4).map((item, i) => <button className="history-card" type="button" key={`${item.title}-${i}`} onClick={() => selectCreation(normalizeCreation(item, i))}><img src={item.image || demoCreations[i % demoCreations.length].image} alt={`${item.title || "Generated world"} thumbnail`}/><span className="history-play"><Play size={13} fill="currentColor"/></span><b>{item.title || "Untitled world"}</b><small>{item.type || "Creation"}</small></button>)}</div></div>
          </section>
        </div>}

        {activeNav !== "Home" && (
          <section className="collection-page">
            {activeNav === "Settings" ? (
              <div className="panel settings-panel">
                <div className="collection-heading"><span className="title-icon"><Settings2 size={18}/></span><div><h1>Settings</h1><p>Choose the defaults for your WorldForge workspace.</p></div></div>
                <form onSubmit={saveSettings}>
                  <fieldset className="settings-fields">
                    <legend>Generation defaults</legend>
                    <label className="settings-field" htmlFor="default-mode">Default generation mode
                      <select id="default-mode" name="mode" value={settings.mode} onChange={event => setSettings(current => ({ ...current, mode: event.target.value }))}>
                        {MODES.map(item => <option key={item}>{item}</option>)}
                      </select>
                    </label>
                    <label className="settings-field" htmlFor="default-style">Default visual style
                      <select id="default-style" name="style" value={settings.style} onChange={event => setSettings(current => ({ ...current, style: event.target.value }))}>
                        {STYLES.map(item => <option key={item}>{item}</option>)}
                      </select>
                    </label>
                    <label className="settings-field" htmlFor="default-action">Default world action
                      <select id="default-action" name="action" value={settings.action} onChange={event => setSettings(current => ({ ...current, action: event.target.value }))}>
                        {ACTIONS.filter(item => item !== "Custom").map(item => <option key={item}>{item}</option>)}
                      </select>
                    </label>
                  </fieldset>
                  <fieldset className="settings-fields">
                    <legend>Workspace preferences</legend>
                    <label className="settings-checkbox" htmlFor="keyboard-controls">
                      <input id="keyboard-controls" name="keyboardControls" type="checkbox" checked={settings.keyboardControls} onChange={event => setSettings(current => ({ ...current, keyboardControls: event.target.checked }))}/>
                      <span><strong>Enable keyboard movement</strong><small>Use W, A, S, and D to control a connected world.</small></span>
                    </label>
                  </fieldset>
                  {persistenceError && <p className="settings-warning" role="status">{persistenceError}</p>}
                  <div className="settings-footer"><small>Preferences are saved only in this browser.</small><button className="generate-button" type="submit"><Check size={16}/> Save settings</button></div>
                </form>
              </div>
            ) : (
              <div className="panel collection-panel">
                <div className="collection-heading"><span className="title-icon">{activeNav === "Explore" ? <Compass size={18}/> : activeNav === "History" ? <Clock3 size={18}/> : <Heart size={18}/>}</span><div><h1>{activeNav}</h1><p>{activeNav === "Explore" ? "Browse worlds and find inspiration for your next creation." : activeNav === "History" ? "Revisit your recent creations." : "Your saved worlds, all in one place."}</p></div></div>
                {activeNav === "Explore" && <div className="explore-filters"><label htmlFor="explore-type">Style</label><select id="explore-type" name="type" value={exploreType} onChange={event => setExploreType(event.target.value)}><option>All</option>{Array.from(new Set(allCreations.map(item => item.type))).map(type => <option key={type}>{type}</option>)}</select></div>}
                {activeNav === "History" && historyError && <p className="settings-warning" role="status">{historyError} Showing available local samples.</p>}
                <CreationGrid
                  items={activeNav === "Explore" ? exploredCreations : activeNav === "History" ? searchResults : favoriteCreations}
                  favorites={favorites}
                  onToggleFavorite={toggleFavorite}
                  onSelect={selectCreation}
                  emptyMessage={activeNav === "Favorites" && !query.trim() ? "Save a creation with the heart button and it will appear here." : "No creations match your search."}
                />
              </div>
            )}
          </section>
        )}

        <footer className="footer-strip"><div><Cpu/><span><b>AI-powered creation</b><small>Model-ready workflow</small></span></div><div><Zap/><span><b>Real-time controls</b><small>WASD interaction</small></span></div><div><Radio/><span><b>Live connection</b><small>WebRTC-ready client</small></span></div><div><Layers3/><span><b>Built to explore</b><small>WorldForge studio</small></span></div></footer>
      </main>
      {toast && <div className="toast" role="status"><Check size={16}/>{toast}</div>}
    </div>
  );
}

export default App;