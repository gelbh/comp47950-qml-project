import type * as P from "plotly.js";

declare global {
  namespace Plotly {
    type Data = P.Data;
    type Layout = P.Layout;
    type LayoutAxis = P.LayoutAxis;
  }
}
