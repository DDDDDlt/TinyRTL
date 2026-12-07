// TinyRTL: group C, sample 6 (14B)
module TopModule (
    input  clk,
    input  w,
    input  R,
    input  E,
    input  L,
    output Q
);

reg Q_reg;

always @(posedge clk) begin
    if (L)
        Q_reg <= R;
    else if (E)
        Q_reg <= w;
end

assign Q = Q_reg;

endmodule
