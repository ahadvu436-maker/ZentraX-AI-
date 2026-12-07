import Head from "next/head";
import Link from "next/link";
import { ArrowUpRight, Bot, Compass, Globe2, LockKeyhole, Search, ShieldCheck, Sparkles, Zap } from "lucide-react";

const features = [
  {
    name: "ZentraX Browser",
    eyebrow: "PRIVATE BROWSING",
    description: "Explore the web with privacy and security built into the experience.",
    icon: Compass,
    tone: "blue",
    status: "IN DEVELOPMENT",
    href: null,
  },
  {
    name: "ZentraX Security",
    eyebrow: "ZERO TRUST PROTECTION",
    description: "A central place for identity, access, threat awareness and protection.",
    icon: ShieldCheck,
    tone: "violet",
    status: "IN DEVELOPMENT",
    href: null,
  },
  {
    name: "ZentraX Assistant",
    eyebrow: "INTELLIGENT ASSISTANCE",
    description: "Work through questions, ideas and research with your AI assistant.",
    icon: Bot,
    tone: "cyan",
    status: "OPEN ASSISTANT",
    href: "/app",
  },
  {
    name: "ZentraX Search",
    eyebrow: "AI-POWERED DISCOVERY",
    description: "Find information through a focused, privacy-conscious search experience.",
    icon: Search,
    tone: "blue",
    status: "IN DEVELOPMENT",
    href: null,
  },
];

export default function HomePage() {
  return (
    <>
      <Head>
        <title>ZentraX AI — Secure. Intelligent. Sovereign.</title>
        <meta name="description" content="The sovereign intelligence layer for autonomous enterprise AI." />
        <meta name="theme-color" content="#050b1b" />
      </Head>
      <div className="zx-shell">
        <header className="zx-topbar">
          <Link href="/" className="zx-brand" aria-label="ZentraX AI home">
            <span className="zx-brand-mark"><span>ZX</span><i /></span>
            <span className="zx-brand-name">ZentraX <b>AI</b></span>
          </Link>
          <div className="zx-top-actions">
            <span className="zx-private"><LockKeyhole size={14} /> Privacy-first platform</span>
            <span className="zx-avatar">ZX</span>
          </div>
        </header>

        <main className="zx-main">
          <section className="zx-hero">
            <div className="zx-hero-copy">
              <div className="zx-kicker"><span /> SECURE · INTELLIGENT · SOVEREIGN</div>
              <h1>Your intelligence.<br /><em>Under your control.</em></h1>
              <p>One connected ecosystem for AI, cybersecurity, private browsing and intelligent search.</p>
              <div className="zx-hero-meta"><span><ShieldCheck size={15} /> Security-led design</span><span><Globe2 size={15} /> Built for a connected world</span></div>
            </div>
            <div className="zx-orbit-art" aria-hidden="true">
              <div className="zx-orbit zx-orbit-one" /><div className="zx-orbit zx-orbit-two" />
              <div className="zx-core"><div className="zx-core-brain"><Sparkles size={47} strokeWidth={1.25} /></div><ShieldCheck className="zx-core-shield" size={58} strokeWidth={1.35} /></div>
              <span className="zx-node zx-node-a" /><span className="zx-node zx-node-b" /><span className="zx-node zx-node-c" />
            </div>
          </section>

          <section className="zx-section-head">
            <div><div className="zx-section-label">THE ZENTRAX ECOSYSTEM</div><h2>Four powerful experiences. One secure platform.</h2></div>
            <span className="zx-count">01 <i>/</i> 04</span>
          </section>

          <section className="zx-feature-grid" aria-label="ZentraX AI features">
            {features.map((feature, index) => {
              const Icon = feature.icon;
              const content = <>
                <div className="zx-card-top"><span className={`zx-feature-icon ${feature.tone}`}><Icon size={25} strokeWidth={1.7} /></span><span className="zx-card-index">0{index + 1}</span></div>
                <div className="zx-card-body"><div className="zx-eyebrow">{feature.eyebrow}</div><h3>{feature.name}</h3><p>{feature.description}</p></div>
                <div className="zx-card-bottom"><span className={feature.href ? "zx-status zx-status-live" : "zx-status"}><i />{feature.status}</span><span className="zx-card-arrow"><ArrowUpRight size={19} /></span></div>
                <div className="zx-card-glow" />
              </>;
              return feature.href ? <Link href={feature.href} className={`zx-feature-card ${feature.tone}`} key={feature.name}>{content}</Link> : <article className={`zx-feature-card ${feature.tone}`} key={feature.name} aria-label={`${feature.name}, in development`}>{content}</article>;
            })}
          </section>

          <section className="zx-security-strip">
            <div className="zx-strip-icon"><LockKeyhole size={21} /></div>
            <div><strong>Security governs every technology.</strong><p>No technology operates beyond security.</p></div>
            <div className="zx-strip-right"><Zap size={16} /> ZERO TRUST PRINCIPLES</div>
          </section>
          <footer className="zx-footer"><span>© {new Date().getFullYear()} ZentraX AI</span><span>Building a safer intelligent world</span></footer>
        </main>
      </div>
    </>
  );
}
