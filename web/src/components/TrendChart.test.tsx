import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MAX_SERIES, TrendChart } from "./TrendChart";

const runs = [
  { id: "r1", label: "run one", sublabel: "aaaaaaa" },
  { id: "r2", label: "run two", sublabel: "bbbbbbb" },
];

describe("TrendChart", () => {
  it("shows an empty message without data", () => {
    render(<TrendChart title="t" runs={[]} series={[]} />);
    expect(screen.getByText(/No completed runs/)).toBeInTheDocument();
  });

  it("renders a legend for several series and a table view", async () => {
    render(
      <TrendChart
        title="Scores"
        runs={runs}
        series={[
          { key: "a", label: "v1/a", values: [0.5, 1] },
          { key: "b", label: "v1/b", values: [null, 0.25] },
        ]}
      />,
    );
    expect(screen.getByRole("list", { name: "Series" })).toHaveTextContent("v1/a");
    expect(screen.getByRole("img", { name: "Scores" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Show table" }));
    const table = screen.getByRole("table");
    expect(table).toHaveTextContent("run two");
    expect(table).toHaveTextContent("25.0%");
    expect(table).toHaveTextContent("–");
  });

  it("omits the legend for one series and caps the number of lines", () => {
    const many = Array.from({ length: MAX_SERIES + 2 }, (_, i) => ({ key: `s${i}`, label: `s${i}`, values: [0.1, 0.2] }));
    const { container, rerender } = render(<TrendChart title="t" runs={runs} series={many.slice(0, 1)} />);
    expect(screen.queryByRole("list", { name: "Series" })).toBeNull();
    rerender(<TrendChart title="t" runs={runs} series={many} />);
    expect(container.querySelectorAll("path.line")).toHaveLength(MAX_SERIES);
    expect(screen.getByText("+2 more (see table)")).toBeInTheDocument();
  });

  it("shows a tooltip on hover and opens the run on click", () => {
    const onSelect = vi.fn();
    const { container } = render(
      <TrendChart title="t" runs={runs} series={[{ key: "a", label: "v1/a", values: [0.5, 1] }]} onSelectRun={onSelect} />,
    );
    const svg = container.querySelector("svg")!;
    svg.getBoundingClientRect = () => ({ left: 0, top: 0, width: 720, height: 240, right: 720, bottom: 240, x: 0, y: 0, toJSON: () => ({}) });
    const hit = container.querySelector("rect.hit")!;
    fireEvent.pointerMove(hit, { clientX: 700, clientY: 50 });
    const tip = screen.getByTestId("trend-tooltip");
    expect(tip).toHaveTextContent("run two");
    expect(tip).toHaveTextContent("100.0%");
    fireEvent.click(hit);
    expect(onSelect).toHaveBeenCalledWith("r2");
    fireEvent.pointerLeave(hit);
    expect(screen.queryByTestId("trend-tooltip")).toBeNull();
  });
});
