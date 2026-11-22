// Build the TS entry point into a single Spicetify extension file.
// Spicetify extensions run as plain JS in the Spotify client and access the
// `Spicetify` global; no bundler runtime is needed beyond esbuild's.

import esbuild from "esbuild";

const isWatch = process.argv.includes("--watch");

/** @type {import("esbuild").BuildOptions} */
const options = {
  entryPoints: ["src/app.tsx"],
  bundle: true,
  outfile: "ttml-sync.mjs",
  format: "esm",
  target: "es2020",
  // Classic JSX: emit React.createElement(...) directly. Spicetify injects the
  // `React` global, so we avoid the react/jsx-runtime package dependency.
  jsx: "transform",
  loader: { ".ts": "ts", ".tsx": "tsx", ".css": "text" },
  legalComments: "none",
  define: {
    "process.env.NODE_ENV": '"production"',
  },
};

if (isWatch) {
  const ctx = await esbuild.context(options);
  await ctx.watch();
  console.log("watching src/app.tsx -> ttml-sync.mjs");
} else {
  await esbuild.build(options);
  console.log("built ttml-sync.mjs");
}