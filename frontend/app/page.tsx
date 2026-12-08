"use client";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ChevronDown, Sparkles } from "lucide-react";


import { useEffect, useRef, useState, type FormEvent } from "react";
import { BookOpen, Check, Ellipsis, ExternalLink, Globe2, History, Menu, MessageSquare, Moon, Pencil, Pin, PinOff, Plus, Send, Square, Sun, Trash2, X } from "lucide-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Button } from "@/components/ui/button";

type Source = { url: string; title: string; content: string };
type Verification = { sentences: number; cited: number; repaired: number; removed: number; sources: number };
type Turn = { question: string; answer: string; sources: Source[]; verification?: Verification; followups?: string[] };
type Thread = { id: string; turns: Turn[] };
type SavedTurn = Turn & { thread_id: string };
type Mode = "web" | "chat";

const prompts = [
  ["Career", "How to become top LinkedIn creator"],
  ["Marketing", "Ad campaign for your brand"],
  ["Jobs", "Search for most recent AI engineering jobs"],
  ["Learning", "Best AI engineering courses"],
];


const MODELS = [
  { id: "fast", label: "Prama Fast", description: "Quick answers" },
  { id: "balanced", label: "Prama Balanced", description: "Default research" },
  { id: "deep", label: "Prama Deep", description: "Thorough synthesis" },
] as const;

type ModelId = (typeof MODELS)[number]["id"];

async function readEvents(response: Response, onEvent: (name: string, data: string) => void) {
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const name = block.match(/^event: (.+)$/m)?.[1];
        const data = block.match(/^data: (.+)$/m)?.[1];
        if (name && data) onEvent(name, data);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function PramaMark({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 64 64" aria-hidden="true" focusable="false">
      <rect x="8" y="7" width="11" height="47" rx="5.5" fill="currentColor" />
      <circle cx="36" cy="25" r="13.5" fill="none" stroke="currentColor" strokeWidth="9" />
      <circle cx="36" cy="25" r="6" fill="#F5A800" />
    </svg>
  );
}

function hostOf(url: string) {
  try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return url; }
}

function CitationChip({ number, source }: { number: number; source?: Source }) {
  return (
    <span className="citation-wrap">
      <a className="citation" href={source?.url ?? "#"} target="_blank" rel="noopener noreferrer"
        aria-label={source ? `Source ${number}: ${source.title}` : `Source ${number}`}>{number}</a>
      {source && (
        <span className="citation-card" role="tooltip">
          <span className="citation-domain">{hostOf(source.url)}</span>
          <strong>{source.title}</strong>
          <span className="citation-snippet">{source.content.slice(0, 240)}{source.content.length > 240 ? "…" : ""}</span>
        </span>
      )}
    </span>
  );
}

function answerMarkdown(turn: Turn) {
  return turn.answer.replace(/\[(\d+)\](?!\()/g, (citation, number) => {
    const source = turn.sources[Number(number) - 1];
    return source ? citation + "(" + source.url.replaceAll("(", "%28").replaceAll(")", "%29") + ")" : citation;
  });
}

export default function Home() {
  const [model, setModel] = useState<ModelId>("balanced"); // state: selected model
  const activeModel = MODELS.find((item) => item.id === model) ?? MODELS[1];
  const [threads, setThreads] = useState<Thread[]>([]);
  const [current, setCurrent] = useState<Thread | null>(null);
  const [mode, setMode] = useState<Mode>("web");
  const [question, setQuestion] = useState("");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [menu, setMenu] = useState(false);
  const [selectedSource, setSelectedSource] = useState<Source | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">("light");
  // Sidebar organisation, kept in this browser: custom names, pinned searches (newest pin first) and
  // deleted searches (so history loaded from Supabase does not bring them back).
  const [names, setNames] = useState<Record<string, string>>({});
  const [pinned, setPinned] = useState<string[]>([]);
  const [editing, setEditing] = useState<{ id: string; value: string } | null>(null);
  const [actions, setActions] = useState<{ id: string; top: number; left: number } | null>(null);
  const pinnedRef = useRef<string[]>([]);
  const session = useRef("");
  const request = useRef<AbortController | null>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const [suggestionIndex, setSuggestionIndex] = useState(0);
  const [composerFocused, setComposerFocused] = useState(false);
  const latest = current?.turns[current.turns.length - 1];
  const followups = busy ? [] : latest?.followups ?? [];
  const followupKey = followups.join("\n");
  const suggestion = followups.length ? followups[suggestionIndex % followups.length] : "";

  // Show one follow-up at a time as placeholder text. Rotate slowly, and only while the
  // composer is idle, so the hint never changes while someone is reading or typing.
  useEffect(() => setSuggestionIndex(0), [followupKey]);
  useEffect(() => {
    if (followups.length < 2 || composerFocused || question) return;
    const timer = setInterval(() => setSuggestionIndex((index) => index + 1), 12000);
    return () => clearInterval(timer);
  }, [followupKey, followups.length, composerFocused, question]);

  useEffect(() => {
    const key = localStorage.getItem("prama-session") || localStorage.getItem("fieldwork-session") || crypto.randomUUID();
    localStorage.setItem("prama-session", key);
    session.current = key;
    const savedTheme = localStorage.getItem("prama-theme") as "light" | "dark" | null;
    const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const initial = savedTheme ?? (systemDark ? "dark" : "light");
    setTheme(initial);
    document.documentElement.dataset.theme = initial;
    try { setThreads(JSON.parse(localStorage.getItem("prama-threads") || localStorage.getItem("fieldwork-threads") || "[]")); } catch {}
    try { setNames(JSON.parse(localStorage.getItem("prama-names") || "{}")); } catch {}
    try {
      pinnedRef.current = JSON.parse(localStorage.getItem("prama-pinned") || "[]");
      setPinned(pinnedRef.current);
    } catch {}
    const controller = new AbortController();
    fetch("/api/search", { headers: { "x-session-id": key }, signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) return;
        const rows: SavedTurn[] = await response.json();
        const grouped = new Map<string, Thread>();
        for (const row of rows) {
          const thread = grouped.get(row.thread_id) || { id: row.thread_id, turns: [] };
          thread.turns.unshift(row);
          grouped.set(row.thread_id, thread);
        }
        let hidden: string[] = [];
        try { hidden = JSON.parse(localStorage.getItem("prama-hidden") || "[]"); } catch {}
        setThreads((local) => [...local, ...Array.from(grouped.values())
          .filter((thread) => !hidden.includes(thread.id) && !local.some(({ id }) => id === thread.id))]);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!actions) return;
    const close = (event: Event) => {
      if (event instanceof MouseEvent && (event.target as Element).closest?.(".history-menu")) return;
      if (event instanceof KeyboardEvent && event.key !== "Escape") return;
      setActions(null);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
      window.removeEventListener("resize", close);
    };
  }, [actions]);

  function store(key: string, value: unknown) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch {}
  }

  function finishEditing() {
    if (!editing) return;
    const name = editing.value.trim().slice(0, 80);
    if (name) {
      const next = { ...names, [editing.id]: name };
      setNames(next);
      store("prama-names", next);
    }
    setEditing(null);
  }

  function togglePin(id: string) {
    const next = pinnedRef.current.includes(id) ? pinnedRef.current.filter((item) => item !== id) : [id, ...pinnedRef.current];
    pinnedRef.current = next;
    setPinned(next);
    store("prama-pinned", next);
    setActions(null);
  }

  function remove(thread: Thread) {
    setActions(null);
    if (!window.confirm(`Delete "${names[thread.id] ?? thread.turns[0].question}"? This can't be undone.`)) return;
    setThreads((existing) => {
      const next = existing.filter(({ id }) => id !== thread.id);
      store("prama-threads", next);
      return next;
    });
    let hidden: string[] = [];
    try { hidden = JSON.parse(localStorage.getItem("prama-hidden") || "[]"); } catch {}
    store("prama-hidden", [thread.id, ...hidden.filter((id) => id !== thread.id)].slice(0, 500));
    const nextNames = { ...names };
    delete nextNames[thread.id];
    setNames(nextNames);
    store("prama-names", nextNames);
    if (pinnedRef.current.includes(thread.id)) togglePin(thread.id);
    if (current?.id === thread.id) open(null);
  }

  function historyRow(thread: Thread) {
    const title = names[thread.id] ?? thread.turns[0].question;
    const isPinned = pinned.includes(thread.id);
    if (editing?.id === thread.id) {
      return (
        <form key={thread.id} className="history-edit" onSubmit={(event) => { event.preventDefault(); finishEditing(); }}>
          <input autoFocus aria-label="Rename search" maxLength={80}
            value={editing.value} onChange={(event) => setEditing({ id: thread.id, value: event.target.value })}
            onFocus={(event) => event.target.select()}
            onBlur={(event) => { if (!event.target.dataset.cancelled) finishEditing(); }}
            onKeyDown={(event) => {
              if (event.key !== "Escape") return;
              event.currentTarget.dataset.cancelled = "1";
              setEditing(null);
            }} />
        </form>
      );
    }
    return (
      <div key={thread.id} className={"history-row " + (current?.id === thread.id || actions?.id === thread.id ? "active" : "")}>
        <button className="history-item" onClick={() => open(thread)} disabled={busy} title={title}>
          <span>{title}</span>
        </button>
        <button className={"history-action " + (isPinned ? "pinned" : "")} aria-label={isPinned ? `Unpin ${title}` : `Pin ${title}`}
          title={isPinned ? "Unpin" : "Pin"} onClick={() => togglePin(thread.id)}>
          {isPinned ? <PinOff size={14} /> : <Pin size={14} />}
        </button>
        <button className="history-action" aria-label={`More options for ${title}`} aria-haspopup="menu" aria-expanded={actions?.id === thread.id}
          onClick={(event) => {
            const box = event.currentTarget.getBoundingClientRect();
            setActions(actions?.id === thread.id ? null
              : { id: thread.id, top: Math.min(box.bottom + 4, window.innerHeight - 140), left: Math.min(box.left, window.innerWidth - 180) });
          }}>
          <Ellipsis size={15} />
        </button>
        {actions?.id === thread.id && (
          <div className="history-menu" role="menu" style={{ top: actions.top, left: actions.left }}>
            <button role="menuitem" onClick={() => togglePin(thread.id)}>
              {isPinned ? <><PinOff size={15} /> Unpin</> : <><Pin size={15} /> Pin</>}
            </button>
            <button role="menuitem" onClick={() => { setActions(null); setEditing({ id: thread.id, value: title }); }}>
              <Pencil size={15} /> Rename
            </button>
            <button role="menuitem" className="danger" disabled={busy} onClick={() => remove(thread)}>
              <Trash2 size={15} /> Delete
            </button>
          </div>
        )}
      </div>
    );
  }

  function open(thread: Thread | null) {
    if (request.current) return;
    setCurrent(thread);
    setQuestion("");
    setError("");
    setStatus("");
    setMenu(false);
    setSelectedSource(null);
    window.scrollTo(0, 0);
    composer.current?.focus();
  }

  async function submit(value: string) {
    const clean = value.trim();
    if (!clean || request.current || !session.current) return;
    const thread = current || { id: crypto.randomUUID(), turns: [] };
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setQuestion("");
    setError("");
    setStatus("Starting research");
    let turn: Turn = { question: clean, answer: "", sources: [] };
    let completed = false;
    const update = () => setCurrent({ ...thread, turns: [...thread.turns, turn] });
    update();
    try {
      const response = await fetch("/api/search?thread=" + thread.id, {
        method: "POST",
        signal: controller.signal,
        headers: { "content-type": "application/json", "x-session-id": session.current },
        body: JSON.stringify({
          question: clean,
          mode,
          model,
          history: thread.turns.slice(-8).map(({ question, answer }) => ({ question, answer }))
        }),
      });
      if (!response.ok) {
        const data = await response.json();
        throw new Error(typeof data.detail === "string" ? data.detail : "The request could not be processed.");
      }
      await readEvents(response, (kind, raw) => {
        const data = JSON.parse(raw);
        if (kind === "status") setStatus(data.message);
        if (kind === "sources") turn = { ...turn, sources: data };
        if (kind === "verification") turn = { ...turn, verification: data };
        if (kind === "followups") turn = { ...turn, followups: data };
        if (kind === "token") turn = { ...turn, answer: turn.answer + data.text };
        if (kind === "error") throw new Error(data.message);
        if (kind === "done") completed = true;
        update();
      });
      if (!completed) throw new Error("The stream ended early. Try again.");
    } catch (failure) {
      setError(controller.signal.aborted ? "Answer stopped." : failure instanceof Error ? failure.message : "Something went wrong.");
      if (!turn.answer) {
        setCurrent(thread.turns.length ? thread : null);
        setQuestion(clean);
      }
    } finally {
      if (completed || turn.answer) {
        const updated = { ...thread, turns: [...thread.turns, turn] };
        setThreads((existing) => {
          // Keep the 30 most recent searches, plus any pinned ones beyond that.
          const next = [updated, ...existing.filter(({ id }) => id !== updated.id)]
            .filter((item, position) => position < 30 || pinnedRef.current.includes(item.id));
          try { localStorage.setItem("prama-threads", JSON.stringify(next)); } catch {}
          return next;
        });
      }
      request.current = null;
      setBusy(false);
      setStatus((message) => message.startsWith("Supabase") ? message : "");
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void submit(question);
  }

  return (
    <div className="shell">
      <aside className={"rail " + (menu ? "rail-open" : "")}>
        <button className="brand" onClick={() => open(null)}><PramaMark className="brand-mark" /> Prama</button>
        <Button className="new-search" onClick={() => open(null)} disabled={busy}><Plus size={17} /> New search</Button>
        <nav aria-label="Searches">
          {pinned.some((id) => threads.some((thread) => thread.id === id)) && <>
            <div className="history-label"><Pin size={16} /> Pinned</div>
            {pinned.map((id) => threads.find((thread) => thread.id === id)).filter((thread): thread is Thread => !!thread).map(historyRow)}
          </>}
          <div className="history-label"><History size={16} /> Recent searches</div>
          {threads.length === 0 && <p className="history-empty">Your searches will appear here.</p>}
          {threads.filter((thread) => !pinned.includes(thread.id)).map(historyRow)}
        </nav>
      </aside>
      <main>
        <header className="top">
          <Button className="mobile-menu" aria-label={menu ? "Close menu" : "Open menu"} onClick={() => setMenu(!menu)}>{menu ? <X size={20} /> : <Menu size={20} />}</Button>
          <Button className="theme-toggle" aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"} onClick={() => {
            const next = theme === "light" ? "dark" : "light";
            setTheme(next);
            localStorage.setItem("prama-theme", next);
            document.documentElement.dataset.theme = next;
          }}>{theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}</Button>
          <span><BookOpen size={16} /> Research workspace</span>
        </header>
        <div className={current ? "workspace conversation" : "workspace welcome"}>
          {!current && <div className="intro"><div className="intro-icon"><PramaMark /></div><h1>Ask. Verify. Know.</h1><p>Answers you can check, grounded in sources you can open.</p></div>}
          {current?.turns.map((turn, index) => (
            <article className="turn" key={index}>
              {index === 0 ? <h1>{turn.question}</h1> : <h2>{turn.question}</h2>}
              <div className="turn-layout">
                <div className="turn-main">
                  {turn.answer && <div className="answer"><Markdown remarkPlugins={[remarkGfm]} disallowedElements={["img"]} components={{
                    a: ({ children, href }) => {
                      const label = String(children);
                      if (/^\d+$/.test(label)) {
                        const number = Number(label);
                        return <CitationChip number={number} source={turn.sources[number - 1]} />;
                      }
                      return <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
                    },
                  }}>{answerMarkdown(turn)}</Markdown></div>}
                </div>
                {turn.sources.length > 0 && <aside className="source-rail" aria-label="Sources">
                  <div className="source-heading">
                    <BookOpen size={16} /> Sources <span className="source-count">{turn.sources.length}</span>
                    {turn.verification && turn.verification.sentences > 0 && <span className="verified" title={`${turn.verification.cited} of ${turn.verification.sentences} sentences cited · ${turn.verification.repaired} repaired · ${turn.verification.removed} removed`}>
                      <Check size={13} /> Verified
                    </span>}
                  </div>
                  {turn.sources.map((source, sourceIndex) => (
                    <button key={source.url} className="source" onClick={() => setSelectedSource(source)}>
                      <small><span>{sourceIndex + 1}</span> {hostOf(source.url)}</small>
                      <strong>{source.title}</strong>
                      <p>{source.content.slice(0, 170)}{source.content.length > 170 ? "…" : ""}</p>
                    </button>
                  ))}
                </aside>}
              </div>
            </article>
          ))}
          <div className="feedback" aria-live="polite">{error ? <p role="alert">{error}</p> : status && <p>{status}{busy ? "…" : ""}</p>}</div>
          <form className="composer" onSubmit={onSubmit}>
            <textarea ref={composer} aria-label="Question" value={question} maxLength={2000} rows={2}
              placeholder={suggestion || (current ? "Ask a follow-up…" : "What do you want to find out?")}
              onChange={(event) => setQuestion(event.target.value)}
              onFocus={() => setComposerFocused(true)}
              onBlur={() => setComposerFocused(false)}
              onKeyDown={(event) => {
                if (event.key === "Tab" && !event.shiftKey && suggestion && !question) { event.preventDefault(); setQuestion(suggestion); return; }
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void submit(question); }
              }} />

            <div className="composer-actions">
              <div className="mode" aria-label="Answer mode">
                <Button type="button" aria-pressed={mode === "web"} onClick={() => setMode("web")}>
                  <Globe2 size={16} /> Web search
                </Button>
                <Button type="button" aria-pressed={mode === "chat"} onClick={() => setMode("chat")}>
                  <MessageSquare size={16} /> Chat
                </Button>
              </div>
              {/* MODEL SELECTOR DROPDOWN */}
              <DropdownMenu>
                <DropdownMenuTrigger
                  type="button"
                  disabled={busy}
                  aria-label="Select model"
                  className="inline-flex items-center gap-1.5 rounded-full border border-border/70 bg-background/80 px-3 py-1.5 text-xs font-medium text-foreground shadow-2xs transition-colors hover:bg-accent hover:text-accent-foreground focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
                >
                  <Sparkles size={14} className="shrink-0 text-amber-500" />
                  <span className="truncate max-w">{activeModel.label}</span>
                  <ChevronDown size={14} className="shrink-0 opacity-70" />

                </DropdownMenuTrigger>

                <DropdownMenuContent
                  align="start"
                  sideOffset={8}
                  className="w-64 rounded-xl border border-border bg-popover p-1.5 text-popover-foreground shadow-lg"
                >
                  <DropdownMenuGroup>
                    <DropdownMenuLabel className="px-2.5 py-1 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                      Model
                    </DropdownMenuLabel>
                  </DropdownMenuGroup>
                  <DropdownMenuSeparator className="my-1 bg-border/60" />
                  <DropdownMenuRadioGroup
                    value={model}
                    onValueChange={(value) => setModel(value as ModelId)}
                    className="flex flex-col gap-0.5"
                  >
                    {MODELS.map((item) => (
                      <DropdownMenuRadioItem
                        key={item.id}
                        value={item.id}
                        className="flex cursor-pointer items-start gap-2.5 rounded-lg py-2 pr-2.5 pl-8 text-left transition-colors focus:bg-accent focus:text-accent-foreground data-[state=checked]:bg-accent/60"
                      >
                        <div className="flex flex-col gap-0.5 leading-tight">
                          <span className="text-xs font-medium text-foreground">{item.label}</span>
                          <span className="text-[11px] text-muted-foreground">{item.description}</span>
                        </div>
                      </DropdownMenuRadioItem>
                    ))}
                  </DropdownMenuRadioGroup>
                </DropdownMenuContent>
              </DropdownMenu>


              {suggestion && !question && (
                <span className="suggestion-hint" aria-hidden="true">
                  <kbd>Tab</kbd> to use suggestion
                </span>
              )}

              {busy ? (
                <Button
                  type="button"
                  className="send"
                  variant="primary"
                  aria-label="Stop answer"
                  onClick={() => request.current?.abort()}
                >
                  <Square size={17} />
                </Button>
              ) : (
                <Button
                  type="submit"
                  className="send"
                  variant="primary"
                  aria-label="Send question"
                  disabled={!question.trim()}
                >
                  <Send size={17} />
                </Button>
              )}
            </div>
          </form>
          {!current && <section className="suggestions" aria-label="Suggested questions">
            {prompts.map(([topic, prompt]) => <button key={topic} onClick={() => { setQuestion(prompt); composer.current?.focus(); }}><span>{topic}</span>{prompt}</button>)}
          </section>}
        </div>
      </main>
      {selectedSource && <div className="source-panel" role="region" aria-label="Source preview">
        <Button className="close" aria-label="Close source preview" onClick={() => setSelectedSource(null)}><X size={20} /></Button>
        <small>{hostOf(selectedSource.url)}</small>
        <h2>{selectedSource.title}</h2>
        <p>{selectedSource.content}</p>
        <a href={selectedSource.url} target="_blank" rel="noopener noreferrer">Open source <ExternalLink size={15} /></a>
      </div>}
    </div>
  );
}
