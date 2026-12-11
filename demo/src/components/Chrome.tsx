import React from 'react';
import { Img, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';

export const COLORS = {
  bgDeep: '#05130C',
  bgSurface: '#0B2317',
  emerald: '#006633',
  emeraldBright: '#10B981',
  violet: '#54008B',
  violetSoft: '#A855F7',
  cyan: '#22D3EE',
  amber: '#FACC15',
  ink: '#F8FAFC',
  muted: '#94A3B8',
  border: 'rgba(16, 185, 129, 0.24)',
};

export const StageBackdrop: React.FC = () => {
  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        background: `radial-gradient(1200px 700px at 15% 15%, rgba(0, 102, 51, 0.34), transparent 60%),
                     radial-gradient(900px 600px at 88% 82%, rgba(84, 0, 139, 0.28), transparent 60%),
                     linear-gradient(145deg, ${COLORS.bgDeep} 0%, #071910 55%, #040D08 100%)`,
      }}
    >
      {/* Subtle architectural court grid */}
      <svg
        width="1920"
        height="1080"
        viewBox="0 0 1920 1080"
        style={{ position: 'absolute', inset: 0, opacity: 0.08 }}
      >
        <rect x="120" y="90" width="1680" height="900" fill="none" stroke="#10B981" strokeWidth="2" />
        <line x1="960" y1="90" x2="960" y2="990" stroke="#A855F7" strokeWidth="2" />
        <line x1="340" y1="90" x2="340" y2="990" stroke="#10B981" strokeWidth="1.5" />
        <line x1="1580" y1="90" x2="1580" y2="990" stroke="#10B981" strokeWidth="1.5" />
        <line x1="340" y1="540" x2="1580" y2="540" stroke="#10B981" strokeWidth="1.5" />
      </svg>
    </div>
  );
};

export const TopBar: React.FC<{ step: string; label: string }> = ({ step, label }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const enter = spring({ frame, fps, config: { damping: 20 } });
  const opacity = interpolate(enter, [0, 1], [0, 1]);
  const y = interpolate(enter, [0, 1], [-14, 0]);

  return (
    <div
      style={{
        position: 'absolute',
        top: 34,
        left: 56,
        right: 56,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        opacity,
        transform: `translateY(${y}px)`,
        zIndex: 20,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
        <div
          style={{
            width: 36,
            height: 36,
            borderRadius: '50%',
            background: 'linear-gradient(135deg, #A3E635 0%, #10B981 100%)',
            boxShadow: '0 0 24px rgba(16, 185, 129, 0.45)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: '#05130C',
            fontWeight: 900,
            fontSize: 18,
            fontFamily: 'Inter, system-ui, sans-serif',
          }}
        >
          CL
        </div>
        <div style={{ fontFamily: 'Inter, system-ui, sans-serif' }}>
          <div style={{ color: COLORS.ink, fontSize: 20, fontWeight: 700, letterSpacing: '-0.02em' }}>
            Court Lab
          </div>
          <div style={{ color: COLORS.muted, fontSize: 12, letterSpacing: '0.08em', textTransform: 'uppercase' }}>
            SAM 3D Body · DINOv3 Explainability
          </div>
        </div>
      </div>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          padding: '8px 18px',
          borderRadius: 999,
          background: 'rgba(11, 35, 23, 0.85)',
          border: `1px solid ${COLORS.border}`,
          fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
          fontSize: 14,
          color: COLORS.ink,
        }}
      >
        <span style={{ color: COLORS.emeraldBright, fontWeight: 700 }}>{step}</span>
        <span style={{ color: COLORS.muted }}>·</span>
        <span>{label}</span>
      </div>
    </div>
  );
};

function splitPhrases(text: string): string[] {
  const raw = text
    .split(/(?<=[.,;—])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const chunks: string[] = [];
  for (const part of raw) {
    if (part.length <= 68) {
      chunks.push(part);
    } else {
      const words = part.split(/\s+/);
      let cur = '';
      for (const w of words) {
        if ((cur + ' ' + w).trim().length > 62) {
          chunks.push(cur.trim());
          cur = w;
        } else {
          cur = `${cur} ${w}`.trim();
        }
      }
      if (cur) chunks.push(cur);
    }
  }
  return chunks;
}

export const CaptionBar: React.FC<{ text: string; audioStartFrame: number; audioDurationFrames: number }> = ({
  text,
  audioStartFrame,
  audioDurationFrames,
}) => {
  const frame = useCurrentFrame();
  const rel = frame - audioStartFrame;
  if (rel < -6 || rel > audioDurationFrames + 12) return null;

  const phrases = splitPhrases(text);
  const totalChars = phrases.reduce((sum, p) => sum + p.length, 0);
  let acc = 0;
  let active = phrases[0] || '';
  for (const phrase of phrases) {
    const start = (acc / totalChars) * audioDurationFrames;
    acc += phrase.length;
    const end = (acc / totalChars) * audioDurationFrames;
    if (rel >= start && rel <= end + 8) {
      active = phrase;
      break;
    }
  }

  const fadeIn = interpolate(rel, [-4, 6], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const fadeOut = interpolate(rel, [audioDurationFrames - 4, audioDurationFrames + 10], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  return (
    <div
      style={{
        position: 'absolute',
        bottom: 36,
        left: 0,
        right: 0,
        display: 'flex',
        justifyContent: 'center',
        opacity: Math.min(fadeIn, fadeOut),
        zIndex: 30,
      }}
    >
      <div
        style={{
          maxWidth: 1180,
          padding: '13px 28px',
          borderRadius: 16,
          background: 'rgba(5, 15, 10, 0.86)',
          border: '1px solid rgba(255, 255, 255, 0.14)',
          boxShadow: '0 16px 40px rgba(0, 0, 0, 0.5)',
          color: '#F8FAFC',
          fontSize: 25,
          lineHeight: 1.35,
          fontWeight: 500,
          textAlign: 'center',
          fontFamily: 'Inter, system-ui, sans-serif',
          letterSpacing: '-0.01em',
        }}
      >
        {active}
      </div>
    </div>
  );
};

export const BrowserWindow: React.FC<{
  src: string;
  title: string;
  scale?: number;
  translateX?: number;
  translateY?: number;
  width?: number;
  height?: number;
}> = ({ src, title, scale = 1, translateX = 0, translateY = 0, width = 1480, height = 870 }) => {
  return (
    <div
      style={{
        width,
        height,
        borderRadius: 20,
        overflow: 'hidden',
        border: '1px solid rgba(255, 255, 255, 0.16)',
        boxShadow: '0 32px 90px rgba(0, 0, 0, 0.65)',
        background: '#0F172A',
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <div
        style={{
          height: 38,
          background: '#0B1E14',
          borderBottom: '1px solid rgba(255, 255, 255, 0.08)',
          display: 'flex',
          alignItems: 'center',
          padding: '0 16px',
          gap: 8,
          flexShrink: 0,
        }}
      >
        <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#EF4444' }} />
        <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#F59E0B' }} />
        <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#10B981' }} />
        <span
          style={{
            marginLeft: 14,
            color: '#94A3B8',
            fontSize: 13,
            fontFamily: 'ui-monospace, monospace',
          }}
        >
          {title}
        </span>
      </div>
      <div style={{ position: 'relative', flex: 1, overflow: 'hidden', background: '#F4F7F5' }}>
        <Img
          src={staticFile(src)}
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'cover',
            objectPosition: 'top center',
            transform: `scale(${scale}) translate(${translateX}px, ${translateY}px)`,
            transformOrigin: 'center center',
          }}
        />
      </div>
    </div>
  );
};
