import katex from "katex";
import "katex/dist/katex.min.css";
import { marked } from "marked";
import { useMemo } from "react";

/**
 * Markdown with `$…$` / `$$…$$` math, matching what Streamlit's `st.markdown` renders.
 * Math is pulled out before markdown parsing so underscores and backslashes survive.
 */
export function renderMarkdown(src: string, inline = false): string {
  const math: string[] = [];
  const stash = (tex: string, display: boolean) => {
    const cleaned = tex.replace(/\\\\(rangle|langle)/g, "\\$1").trim();
    math.push(katex.renderToString(cleaned, { displayMode: display, throwOnError: false }));
    return `@@MATH${math.length - 1}@@`;
  };
  const withPlaceholders = src
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => `\n\n${stash(tex, true)}\n\n`)
    .replace(/(?<![\\$])\$([^$\n]+?)\$/g, (_, tex) => stash(tex, false));
  const html = inline
    ? (marked.parseInline(withPlaceholders, { async: false }) as string)
    : (marked.parse(withPlaceholders, { async: false }) as string);
  return html.replace(/@@MATH(\d+)@@/g, (_, i) => math[Number(i)]);
}

export function Markdown({ children, inline, className }: { children: string; inline?: boolean; className?: string }) {
  const html = useMemo(() => renderMarkdown(children, inline), [children, inline]);
  // biome-ignore lint/security/noDangerouslySetInnerHtml: source text is bundled page copy exported from the repo, not user input
  if (inline) return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
  // biome-ignore lint/security/noDangerouslySetInnerHtml: source text is bundled page copy exported from the repo, not user input
  return <div className={`md ${className ?? ""}`} dangerouslySetInnerHTML={{ __html: html }} />;
}
