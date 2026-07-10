"use client";

import {
  ResponsiveContainer,
  LineChart, Line,
  BarChart, Bar,
  AreaChart, Area,
  PieChart, Pie, Cell,
  ScatterChart, Scatter,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
} from "recharts";
import type { ChartPayload } from "../lib/api";

const COLORS = ["#5b8cff", "#3ecf8e", "#f0a04b", "#c678dd", "#e06c75", "#56b6c2"];
const AXIS = { stroke: "#9aa3b2", fontSize: 12 };
const GRID = "#2a2f3a";

export default function ChartView({ chart }: { chart: ChartPayload }) {
  const { type, x, y, data } = chart;

  const common = (
    <>
      <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
      <XAxis dataKey={x} tick={AXIS} />
      <YAxis tick={AXIS} />
      <Tooltip contentStyle={{ background: "#171a21", border: "1px solid #2a2f3a", borderRadius: 8 }} />
      <Legend wrapperStyle={{ fontSize: 12 }} />
    </>
  );

  return (
    <div className="chartwrap">
      <div className="charttitle">{chart.title}</div>
      <ResponsiveContainer width="100%" height={300}>
        {type === "line" ? (
          <LineChart data={data}>
            {common}
            {y.map((k, i) => (
              <Line key={k} type="monotone" dataKey={k} stroke={COLORS[i % COLORS.length]} dot={false} strokeWidth={2} />
            ))}
          </LineChart>
        ) : type === "area" ? (
          <AreaChart data={data}>
            {common}
            {y.map((k, i) => (
              <Area key={k} type="monotone" dataKey={k} stroke={COLORS[i % COLORS.length]} fill={COLORS[i % COLORS.length]} fillOpacity={0.25} />
            ))}
          </AreaChart>
        ) : type === "scatter" ? (
          <ScatterChart>
            {common}
            <Scatter data={data} dataKey={y[0]} fill={COLORS[0]} />
          </ScatterChart>
        ) : type === "pie" ? (
          <PieChart>
            <Tooltip contentStyle={{ background: "#171a21", border: "1px solid #2a2f3a", borderRadius: 8 }} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Pie data={data} dataKey={y[0]} nameKey={x} outerRadius={110} label>
              {data.map((_, i) => (
                <Cell key={i} fill={COLORS[i % COLORS.length]} />
              ))}
            </Pie>
          </PieChart>
        ) : (
          <BarChart data={data}>
            {common}
            {y.map((k, i) => (
              <Bar key={k} dataKey={k} fill={COLORS[i % COLORS.length]} />
            ))}
          </BarChart>
        )}
      </ResponsiveContainer>
    </div>
  );
}
