imimport { useState } from "react";
import Head from "next/head";
import Link from "next/link";
import {
  ArrowRight,
  Bot,
  Compass,
  Globe2,
  House,
  Info,
  Menu,
  Play,
  Search,
  ShieldCheck,
  Sparkles,
  User,
  X,
} from "lucide-react";
import { HeroBrainCore, ZentraxLogoMark } from "@/components/visuals/ZentraxVisuals";

const features = [
  {
    id: "browser",
    number: "01 / 04",
    name: "ZentraX Browser",
    eyebrow: "PRIVATE BROWSING",
    description: "Explore the web with privacy and security built in.",
    icon: Globe2,
    tone: "violet",
    status: "IN DEVELOPMENT",
    href: "#browser",
  },
  {
    id: "security",
    number: "02 / 04",
    name: "ZentraX Security",
    eyebrow: "ZERO TRUST PROTECTION",
    description: "Identity, access, threat awareness and protection.",
    icon: ShieldCheck,
    tone: "blue",
    status: "IN DEVELOPMENT",
    href: "#security",
  },
  {
    id: "assistant",
    number: "03 / 04",
    name: "ZentraX Assistant",
    eyebrow: "INTELLIGENT ASSISTANCE",
    description: "Work through questions, ideas and research with AI.",
    icon: Bot,
    tone: "gold",
    status: "OPEN ASSISTANT",
    href: "/app",
  },
  {
    id: "search",
    number: "04 / 04",
    name: "ZentraX Search",
    eyebrow: "AI-POWERED DISCOVERY",
    description: "Find information with privacy-conscious search.",
    icon: Search,
    tone: "green",
    status: "IN DEVELOPMENT",
    href: "#search",
  },
];

export default function HomePage() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [demoModalOpen, setDemoModalOpen] = useState(false);

  return (
    <>
      <Head>
        <title>ZentraX AI — Secure. Intelligent. Sovereign.</title>
        <meta
          name="description"
          content="One connected ecosystem for AI, cybersecurity, private browsing and intelligent search."
        />
        <meta name="theme-color" content="#030711" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
      </Head>

      <div className="zx-shell">
        <header className="zx-topbar">
          <div className="zx-brand-group">
            <Link href="/" className="zx-brand" aria-label="ZentraX AI home">
              <ZentraxLogoMark size={48} />
              <span className="zx-brand-name">
                ZentraX <b>AI</b>
              </span>
            </Link>
            <span className="zx-brand-divider" aria-hidden="true" />
          </div>

          <nav className="zx-nav" aria-label="Main navigation">
            <Link className="active" href="/">
              <House size={16} />
              Home
            </Link>
            <a href="#browser">
              <Globe2 size={16} />
              Browser
            </a>
            <a href="#security">
              <ShieldCheck size={16} />
              Security
            </a>
            <a href="#search">
              <Search size={16} />
              Search
            </a>
            <a href="#about">
              <Info size={16} />
              About
            </a>
          </nav>

          <div className="zx-topbar-actions">
            <Link href="/app" className="zx-get-started">
              Get Started <ArrowRight size={16} />
            </Link>
            <button
              type="button"
              className="zx-mobile-menu-btn"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label={mobileMenuOpen ? "Close menu" : "Open menu"}
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X size={20} /> : <Menu size={20} />}
            </button>
          </div>
        </header>

        {mobileMenuOpen && (
          <div className="zx-mobile-drawer">
            <nav aria-label="Mobile navigation">
              <Link href="/" onClick={() => setMobileMenuOpen(false)}>
                <House size={16} /> Home
              </Link>
              <a href="#browser" onClick={() => setMobileMenuOpen(false)}>
                <Globe2 size={16} /> Browser
              </a>
              <a href="#security" onClick={() => setMobileMenuOpen(false)}>
                <ShieldCheck size={16} /> Security
              </a>
              <a href="#search" onClick={() => setMobileMenuOpen(false)}>
                <Search size={16} /> Search
              </a>
              <a href="#about" onClick={() => setMobileMenuOpen(false)}>
                <Info size={16} /> About
              </a>
              <Link
                href="/app"
                className="zx-drawer-cta"
                onClick={() => setMobileMenuOpen(false)}
              >
                Open ZentraX Assistant <ArrowRight size={16} />
              </Link>
            </nav>
          </div>
        )}

        <main className="zx-main">
          <section className="zx-hero">
            <div className="zx-hero-copy">
              <div className="zx-privacy-pill">
                <ShieldCheck size={16} />
                <span>Privacy-first platform</span>
              </div>

              <h1>
                Your intelligence.
                <br />
                <em>Under your control.</em>
              </h1>

              <p>
                One connected ecosystem for AI, cybersecurity, private browsing
                and intelligent search.
              </p>

              <div className="zx-hero-actions">
                <Link href="/app" className="zx-primary-btn">
                  Explore ZentraX <ArrowRight size={17} />
                </Link>
                <button
                  type="button"
                  onClick={() => setDemoModalOpen(true)}
                  className="zx-secondary-btn"
                >
                  <span className="zx-play-ring">
                    <Play size={10} fill="currentColor" />
                  </span>
                  Watch Demo
                </button>
              </div>
            </div>

            <HeroBrainCore />
          </section>

          <div className="zx-value-line">
            <span className="zx-line-wing left" />
            <div className="zx-value-pill">
              SECURE <i>•</i> INTELLIGENT <i>•</i> SOVEREIGN
            </div>
            <span className="zx-line-wing right" />
          </div>

          <section className="zx-section-head" id="ecosystem">
            <div className="zx-section-eyebrow">
              <span className="zx-dot-line left" />
              <span>THE ZENTRAX ECOSYSTEM</span>
              <span className="zx-dot-line right" />
            </div>
            <h2>
              Four powerful experiences. <em>One secure platform.</em>
            </h2>
          </section>

          <section className="zx-feature-grid" aria-label="ZentraX AI features">
            {features.map((feature) => {
              const Icon = feature.icon;
              const isLive = feature.tone === "gold";
              const cardContent = (
                <>
                  <div className="zx-card-row">
                    <div className="zx-feature-icon">
                      <Icon size={28} strokeWidth={1.6} />
                    </div>
                    <div className="zx-card-content">
                      <div className="zx-card-index">
                        <b>{feature.number.split("/")[0].trim()}</b> /{" "}
                        {feature.number.split("/")[1].trim()}
                      </div>
                      <h3>{feature.name}</h3>
                      <p>{feature.description}</p>
                    </div>
                  </div>
                  <div className="zx-card-bottom">
                    <span className={isLive ? "zx-status live" : "zx-status"}>
                      {!isLive && <i className="zx-status-dot" />}
                      {feature.status}
                    </span>
                    <span className="zx-card-arrow">
                      <ArrowRight size={16} />
                    </span>
                  </div>
                </>
              );

              return feature.href === "/app" ? (
                <Link
                  href={feature.href}
                  id={feature.id}
                  className={`zx-feature-card ${feature.tone}`}
                  key={feature.name}
                >
                  {cardContent}
                </Link>
              ) : (
                <a
                  href={feature.href}
                  id={feature.id}
                  className={`zx-feature-card ${feature.tone}`}
                  key={feature.name}
                >
                  {cardContent}
                </a>
              );
            })}
          </section>

          <footer className="zx-bottom-bar" id="about">
            <div className="zx-bottom-left">
              <span className="zx-shield-badge">
                <ShieldCheck size={18} />
              </span>
              <p>
                <strong>Security governs every technology.</strong> No
                technology operates beyond security.
              </p>
            </div>

            <span className="zx-bottom-sep" aria-hidden="true" />

            <div className="zx-bottom-center">
              © {new Date().getFullYear()} ZentraX AI &nbsp; Building a safer
              intelligent world
            </div>

            <div className="zx-bottom-right">
              <span className="zx-cyber-trace" aria-hidden="true" />
              <strong>
                ZentraX AI — Secure. Intelligent. <em>Sovereign.</em>
              </strong>
            </div>
          </footer>
        </main>

        {/* Mobile Bottom Navigation Dock */}
        <nav className="zx-mobile-dock" aria-label="Mobile quick dock">
          <Link href="/" className="active">
            <House size={18} />
            <span>Home</span>
          </Link>
          <a href="#browser">
            <Globe2 size={18} />
            <span>Browser</span>
          </a>
          <Link href="/app" className="zx-dock-center" aria-label="ZentraX AI Core">
            <span>ZX</span>
          </Link>
          <a href="#security">
            <ShieldCheck size={18} />
            <span>Security</span>
          </a>
          <Link href="/login">
            <User size={18} />
            <span>Profile</span>
          </Link>
        </nav>

        {/* Watch Demo Interactive Modal */}
        {demoModalOpen && (
          <div
            className="zx-modal-backdrop"
            onClick={() => setDemoModalOpen(false)}
            role="dialog"
            aria-modal="true"
            aria-label="ZentraX Ecosystem Overview"
          >
            <div
              className="zx-modal-card"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="zx-modal-head">
                <div className="flex items-center gap-2.5">
                  <ZentraxLogoMark size={34} />
                  <div>
                    <h3>ZentraX Sovereign Ecosystem</h3>
                    <p>Zero Trust AI Architecture Preview</p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setDemoModalOpen(false)}
                  aria-label="Close modal"
                >
                  <X size={18} />
                </button>
              </div>
              <div className="zx-modal-body">
                <div className="zx-modal-grid">
                  <div className="zx-modal-item">
                    <Sparkles size={18} className="text-amber-400" />
                    <div>
                      <strong>ZentraX Assistant (Live)</strong>
                      <p>
                        Encrypted multi-agent reasoning & research workspace
                        connected to your intelligence gateway.
                      </p>
                    </div>
                  </div>
                  <div className="zx-modal-item">
                    <ShieldCheck size={18} className="text-sky-400" />
                    <div>
                      <strong>Zero Trust Security Layer</strong>
                      <p>
                        Continuous identity verification, anti-tracking, and
                        end-to-end encrypted sessions.
                      </p>
                    </div>
                  </div>
                  <div className="zx-modal-item">
                    <Compass size={18} className="text-purple-400" />
                    <div>
                      <strong>Private Browser & Sovereign Search</strong>
                      <p>
                        Zero fingerprinting and privacy-conscious AI discovery
                        in active development.
                      </p>
                    </div>
                  </div>
                </div>
                <div className="zx-modal-actions">
                  <Link
                    href="/app"
                    className="zx-primary-btn"
                    onClick={() => setDemoModalOpen(false)}
                  >
                    Launch ZentraX Assistant <ArrowRight size={16} />
                  </Link>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </>
  );
}
