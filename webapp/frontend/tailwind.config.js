/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "-apple-system", "PingFang SC", "Microsoft YaHei", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      colors: {
        ink: {
          950: "#05070d",
          900: "#0a0f1c",
          850: "#0e1424",
          800: "#121a2e",
          700: "#1c2640",
          600: "#2a3657",
        },
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(56,189,248,.25), 0 8px 30px -8px rgba(56,189,248,.35)",
      },
      keyframes: {
        pulseRing: { "0%": { opacity: ".7", transform: "scale(.9)" }, "100%": { opacity: "0", transform: "scale(1.6)" } },
      },
      animation: { pulseRing: "pulseRing 1.6s ease-out infinite" },
    },
  },
  plugins: [],
};
