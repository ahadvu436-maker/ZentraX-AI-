import React from "react";

export function ZentraxLogoMark({ size = 48 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className="zx-logo-svg"
    >
      <defs>
        <linearGradient id="zxSilver" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#FFFFFF" />
          <stop offset="55%" stopColor="#B8D4F5" />
          <stop offset="100%" stopColor="#5A8AC7" />
        </linearGradient>
        <linearGradient id="zxGold" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#FFE885" />
          <stop offset="50%" stopColor="#F5B82E" />
          <stop offset="100%" stopColor="#C87D08" />
        </linearGradient>
        <linearGradient id="brainCircuit" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#00E5FF" />
          <stop offset="50%" stopColor="#5B7FFF" />
          <stop offset="100%" stopColor="#A855F7" />
        </linearGradient>
        <filter id="glowCyan" x="-25%" y="-25%" width="150%" height="150%">
          <feGaussianBlur stdDeviation="2.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {/* Head & Neural Brain Silhouette */}
      <path
        d="M52 10C69 10 83 22 85 39C86 46 84 52 88 58L91 63C92 65 90 67 88 67H83V74C83 79 79 82 74 82H67V92H44V76C38 71 35 63 35 54C35 30 42 10 52 10Z"
        stroke="url(#brainCircuit)"
        strokeWidth="2.4"
        fill="rgba(8, 25, 62, 0.55)"
        filter="url(#glowCyan)"
      />
      {/* Internal Brain Circuit Lines */}
      <path
        d="M54 18C66 18 75 26 76 37M58 26C65 26 70 31 70 38M52 34H66M62 43H75M56 52H72M64 60H77M53 68H68"
        stroke="#38BDF8"
        strokeWidth="1.6"
        strokeLinecap="round"
        opacity="0.85"
      />
      <circle cx="66" cy="34" r="2" fill="#38BDF8" />
      <circle cx="75" cy="43" r="2" fill="#A855F7" />
      <circle cx="72" cy="52" r="2" fill="#FACC15" />
      <circle cx="68" cy="68" r="2" fill="#38BDF8" />

      {/* Bold 3D Z (Metallic Silver) */}
      <path
        d="M10 31H46L42 40L24 61H44L40 70H6L10 61L28 40H8L10 31Z"
        fill="url(#zxSilver)"
        stroke="#E2F1FF"
        strokeWidth="0.8"
      />
      {/* Bold 3D X (Gold) */}
      <path
        d="M42 31H54L61 43L70 31H82L67 50L81 70H69L60 57L50 70H38L54 50L42 31Z"
        fill="url(#zxGold)"
        stroke="#FFF0A6"
        strokeWidth="0.8"
      />
    </svg>
  );
}

export function HeroBrainCore() {
  return (
    <div className="zx-hero-visual" aria-label="ZentraX AI Quantum Neural Core">
      <div className="zx-core-aura" />
      <div className="zx-core-horizon" />

      <svg
        className="zx-core-svg"
        viewBox="0 0 640 500"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <radialGradient id="corePulse" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#00D2FF" stopOpacity="0.55" />
            <stop offset="45%" stopColor="#6366F1" stopOpacity="0.28" />
            <stop offset="75%" stopColor="#9333EA" stopOpacity="0.14" />
            <stop offset="100%" stopColor="#030711" stopOpacity="0" />
          </radialGradient>

          <linearGradient id="brainShell" x1="160" y1="60" x2="480" y2="330" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#38BDF8" />
            <stop offset="48%" stopColor="#6366F1" />
            <stop offset="100%" stopColor="#C084FC" />
          </linearGradient>

          <linearGradient id="brainFill" x1="180" y1="70" x2="460" y2="320" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#082F6E" stopOpacity="0.72" />
            <stop offset="50%" stopColor="#1E1B5E" stopOpacity="0.78" />
            <stop offset="100%" stopColor="#3B0764" stopOpacity="0.75" />
          </linearGradient>

          <linearGradient id="heroZGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#FFFFFF" />
            <stop offset="50%" stopColor="#CBE4FF" />
            <stop offset="100%" stopColor="#699EDB" />
          </linearGradient>

          <linearGradient id="heroXGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#FFF2A6" />
            <stop offset="48%" stopColor="#F6B926" />
            <stop offset="100%" stopColor="#C97B06" />
          </linearGradient>

          <linearGradient id="beamGrad" x1="320" y1="270" x2="320" y2="415" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.7" />
            <stop offset="60%" stopColor="#0EA5E9" stopOpacity="0.25" />
            <stop offset="100%" stopColor="#0284C7" stopOpacity="0" />
          </linearGradient>

          <filter id="neonBloom" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          <filter id="metalShadow" x="-20%" y="-20%" width="140%" height="140%">
            <feDropShadow dx="0" dy="8" stdDeviation="8" floodColor="#020617" floodOpacity="0.85" />
          </filter>
        </defs>

        <circle cx="320" cy="200" r="195" fill="url(#corePulse)" />

        {/* Holographic Pedestal Base */}
        <ellipse cx="320" cy="422" rx="225" ry="44" fill="rgba(4, 16, 42, 0.9)" stroke="#1D7AFC" strokeWidth="2.5" filter="url(#neonBloom)" />
        <ellipse cx="320" cy="416" rx="185" ry="34" fill="rgba(6, 26, 68, 0.85)" stroke="#38BDF8" strokeWidth="2" />
        <ellipse cx="320" cy="410" rx="135" ry="23" fill="rgba(14, 165, 233, 0.22)" stroke="#7DD3FC" strokeWidth="1.5" />
        <ellipse cx="320" cy="406" rx="85" ry="13" fill="rgba(56, 189, 248, 0.45)" />

        {/* Projection Light Beams */}
        <polygon points="235,280 405,280 455,412 185,412" fill="url(#beamGrad)" />
        <line x1="265" y1="295" x2="245" y2="410" stroke="#7DD3FC" strokeWidth="1.2" strokeOpacity="0.55" />
        <line x1="320" y1="290" x2="320" y2="412" stroke="#BAE6FD" strokeWidth="1.6" strokeOpacity="0.7" />
        <line x1="375" y1="295" x2="395" y2="410" stroke="#7DD3FC" strokeWidth="1.2" strokeOpacity="0.55" />

        {/* Orbital Rings */}
        <ellipse
          cx="320"
          cy="195"
          rx="275"
          ry="68"
          transform="rotate(-11 320 195)"
          stroke="rgba(56, 189, 248, 0.65)"
          strokeWidth="1.4"
          strokeDasharray="10 6"
        />
        <ellipse
          cx="320"
          cy="195"
          rx="245"
          ry="84"
          transform="rotate(14 320 195)"
          stroke="rgba(168, 85, 247, 0.55)"
          strokeWidth="1.3"
        />

        {/* Orbiting Nodes */}
        <circle cx="56" cy="242" r="4" fill="#38BDF8" filter="url(#neonBloom)" />
        <circle cx="585" cy="148" r="4.5" fill="#FACC15" filter="url(#neonBloom)" />
        <circle cx="545" cy="252" r="3.5" fill="#C084FC" filter="url(#neonBloom)" />
        <circle cx="95" cy="135" r="3.5" fill="#38BDF8" filter="url(#neonBloom)" />

        {/* Digital Neural Brain */}
        <g filter="url(#neonBloom)">
          <path
            d="M320 62C292 62 271 73 257 86C235 84 212 96 200 116C182 126 172 146 175 168C166 184 168 206 181 221C184 242 201 259 223 263C239 276 263 280 284 274C295 282 308 286 320 286C332 286 345 282 356 274C377 280 401 276 417 263C439 259 456 242 459 221C472 206 474 184 465 168C468 146 458 126 440 116C428 96 405 84 383 86C369 73 348 62 320 62Z"
            fill="url(#brainFill)"
            stroke="url(#brainShell)"
            strokeWidth="3"
          />
          <path
            d="M276 282C285 304 303 314 320 314C337 314 355 304 364 282"
            stroke="#38BDF8"
            strokeWidth="2.4"
            fill="rgba(14, 116, 220, 0.28)"
          />
        </g>

        {/* Neural Circuit Traces */}
        <g stroke="#60A5FA" strokeWidth="1.4" strokeLinecap="round" opacity="0.72">
          <path d="M225 122H262L278 106H305" />
          <path d="M202 158H245L260 142" />
          <path d="M196 196H238L252 212H285" />
          <path d="M222 236H268L282 250" />
          <path d="M415 122H378L362 106H335" stroke="#C084FC" />
          <path d="M438 158H395L380 142" stroke="#C084FC" />
          <path d="M444 196H402L388 212H355" stroke="#C084FC" />
          <path d="M418 236H372L358 250" stroke="#C084FC" />
          <line x1="320" y1="68" x2="320" y2="282" strokeDasharray="4 4" />
        </g>

        <circle cx="262" cy="122" r="2.8" fill="#38BDF8" />
        <circle cx="245" cy="158" r="2.8" fill="#38BDF8" />
        <circle cx="238" cy="196" r="2.8" fill="#38BDF8" />
        <circle cx="378" cy="122" r="2.8" fill="#E879F9" />
        <circle cx="395" cy="158" r="2.8" fill="#E879F9" />
        <circle cx="402" cy="196" r="2.8" fill="#E879F9" />

        {/* Metallic 3D ZX Emblem */}
        <g filter="url(#metalShadow)">
          <path
            d="M206 134H306L296 156L244 216H302L292 238H190L200 216L252 156H196L206 134Z"
            fill="url(#heroZGrad)"
            stroke="#FFFFFF"
            strokeWidth="1.2"
          />
          <path
            d="M312 134H344L366 168L392 134H424L384 185L428 238H395L366 202L337 238H304L348 185L312 134Z"
            fill="url(#heroXGrad)"
            stroke="#FFF4B8"
            strokeWidth="1.2"
          />
        </g>
      </svg>
    </div>
  );
        }
