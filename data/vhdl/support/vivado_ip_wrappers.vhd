-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.2.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity addf_vitis_hls_wrapper is
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(32 - 1 downto 0);
        din1  : in  std_logic_vector(32 - 1 downto 0);
        dout  : out std_logic_vector(32 - 1 downto 0)
    );
end entity;

architecture arch of addf_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component addf_vitis_hls_single_precision_lat_8 is
    port (
        aclk                 : in  std_logic;
        aclken               : in  std_logic;
        s_axis_a_tvalid      : in  std_logic;
        s_axis_a_tdata       : in  std_logic_vector(31 downto 0);
        s_axis_b_tvalid      : in  std_logic;
        s_axis_b_tdata       : in  std_logic_vector(31 downto 0);
        m_axis_result_tvalid : out std_logic;
        m_axis_result_tdata  : out std_logic_vector(31 downto 0)
    );
    end component;
    --------------------- Local signal ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(32 - 1 downto 0);
    signal b_tvalid  : std_logic;
    signal b_tdata   : std_logic_vector(32 - 1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(32 - 1 downto 0);
    signal din0_buf1 : std_logic_vector(32 - 1 downto 0);
    signal din1_buf1 : std_logic_vector(32 - 1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(32 - 1 downto 0);
    signal dout_r    : std_logic_vector(32 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    addf_vitis_hls_single_precision_lat_8_u : component addf_vitis_hls_single_precision_lat_8
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        s_axis_b_tvalid      => b_tvalid,
        s_axis_b_tdata       => b_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    b_tvalid <= '1';
    b_tdata  <= din1_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
                din1_buf1 <= din1;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.2.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity cmpf_vitis_hls_wrapper is
    port (
        clk    : in  std_logic;
        reset  : in  std_logic;
        ce     : in  std_logic;
        din0   : in  std_logic_vector(32 - 1 downto 0);
        din1   : in  std_logic_vector(32 - 1 downto 0);
        opcode : in  std_logic_vector(4 downto 0);
        dout   : out std_logic_vector(1 - 1 downto 0)
    );
end entity;

architecture arch of cmpf_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component cmpf_vitis_hls_single_precision_lat_0 is
    port (
        s_axis_a_tvalid         : in  std_logic;
        s_axis_a_tdata          : in  std_logic_vector(31 downto 0);
        s_axis_b_tvalid         : in  std_logic;
        s_axis_b_tdata          : in  std_logic_vector(31 downto 0);
        s_axis_operation_tvalid : in  std_logic;
        s_axis_operation_tdata  : in  std_logic_vector(7 downto 0);
        m_axis_result_tvalid    : out std_logic;
        m_axis_result_tdata     : out std_logic_vector(7 downto 0)
    );
    end component;
    --------------------- Constant ----------------------
    -- AutoESL opcode
    constant AP_OEQ : std_logic_vector(4 downto 0) := "00001";
    constant AP_OGT : std_logic_vector(4 downto 0) := "00010";
    constant AP_OGE : std_logic_vector(4 downto 0) := "00011";
    constant AP_OLT : std_logic_vector(4 downto 0) := "00100";
    constant AP_OLE : std_logic_vector(4 downto 0) := "00101";
    constant AP_ONE : std_logic_vector(4 downto 0) := "00110";
    constant AP_UNO : std_logic_vector(4 downto 0) := "01000";
    -- FPV6 opcode
    constant OP_EQ  : std_logic_vector(7 downto 0) := "00010100";
    constant OP_GT  : std_logic_vector(7 downto 0) := "00100100";
    constant OP_GE  : std_logic_vector(7 downto 0) := "00110100";
    constant OP_LT  : std_logic_vector(7 downto 0) := "00001100";
    constant OP_LE  : std_logic_vector(7 downto 0) := "00011100";
    constant OP_NE  : std_logic_vector(7 downto 0) := "00101100";
    constant OP_UO  : std_logic_vector(7 downto 0) := "00000100";
    --------------------- Local signal ------------------
    signal a_tvalid    : std_logic;
    signal a_tdata     : std_logic_vector(31 downto 0);
    signal b_tvalid    : std_logic;
    signal b_tdata     : std_logic_vector(31 downto 0);
    signal op_tvalid   : std_logic;
    signal op_tdata    : std_logic_vector(7 downto 0);
    signal r_tvalid    : std_logic;
    signal r_tdata     : std_logic_vector(7 downto 0);
    signal din0_buf1   : std_logic_vector(32 - 1 downto 0);
    signal din1_buf1   : std_logic_vector(32 - 1 downto 0);
    signal opcode_buf1 : std_logic_vector(4 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(1 - 1 downto 0);
    signal dout_r    : std_logic_vector(1 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    cmpf_vitis_hls_single_precision_lat_0_u : component cmpf_vitis_hls_single_precision_lat_0
    port map (
        s_axis_a_tvalid         => a_tvalid,
        s_axis_a_tdata          => a_tdata,
        s_axis_b_tvalid         => b_tvalid,
        s_axis_b_tdata          => b_tdata,
        s_axis_operation_tvalid => op_tvalid,
        s_axis_operation_tdata  => op_tdata,
        m_axis_result_tvalid    => r_tvalid,
        m_axis_result_tdata     => r_tdata
    );

    --------------------- Assignment --------------------
    a_tvalid  <= '1';
    a_tdata   <= din0_buf1;
    b_tvalid  <= '1';
    b_tdata   <= din1_buf1;
    op_tvalid <= '1';
    dout_i    <= r_tdata(0 downto 0);

    --------------------- Opcode ------------------------
    process (opcode_buf1) begin
        case (opcode_buf1) is
            when AP_OEQ => op_tdata <= OP_EQ;
            when AP_OGT => op_tdata <= OP_GT;
            when AP_OGE => op_tdata <= OP_GE;
            when AP_OLT => op_tdata <= OP_LT;
            when AP_OLE => op_tdata <= OP_LE;
            when AP_ONE => op_tdata <= OP_NE;
            when AP_UNO => op_tdata <= OP_UO;
            when others => op_tdata <= OP_EQ;
        end case;
    end process;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1   <= din0;
                din1_buf1   <= din1;
                opcode_buf1 <= opcode;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity divf_vitis_hls_wrapper is
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(32 - 1 downto 0);
        din1  : in  std_logic_vector(32 - 1 downto 0);
        dout  : out std_logic_vector(32 - 1 downto 0)
    );
end entity;

architecture arch of divf_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component divf_vitis_hls_single_precision_lat_28 is
    port (
        aclk                 : in  std_logic;
        aclken               : in  std_logic;
        s_axis_a_tvalid      : in  std_logic;
        s_axis_a_tdata       : in  std_logic_vector(31 downto 0);
        s_axis_b_tvalid      : in  std_logic;
        s_axis_b_tdata       : in  std_logic_vector(31 downto 0);
        m_axis_result_tvalid : out std_logic;
        m_axis_result_tdata  : out std_logic_vector(31 downto 0)
    );
    end component;
    --------------------- Local signals ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(32 - 1 downto 0);
    signal b_tvalid  : std_logic;
    signal b_tdata   : std_logic_vector(32 - 1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(32 - 1 downto 0);
    signal din0_buf1 : std_logic_vector(32 - 1 downto 0);
    signal din1_buf1 : std_logic_vector(32 - 1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(32 - 1 downto 0);
    signal dout_r    : std_logic_vector(32 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    divf_vitis_hls_single_precision_lat_28_u : component divf_vitis_hls_single_precision_lat_28
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        s_axis_b_tvalid      => b_tvalid,
        s_axis_b_tdata       => b_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    b_tvalid <= '1';
    b_tdata  <= din1_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
                din1_buf1 <= din1;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.2.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity mulf_vitis_hls_wrapper is
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(32 -1 downto 0);
        din1  : in  std_logic_vector(32 -1 downto 0);
        dout  : out std_logic_vector(32 -1 downto 0)
    );
end entity;

architecture arch of mulf_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component mulf_vitis_hls_single_precision_lat_4 is
    port (
        aclk                 : in  std_logic;
        aclken               : in  std_logic;
        s_axis_a_tvalid      : in  std_logic;
        s_axis_a_tdata       : in  std_logic_vector(31 downto 0);
        s_axis_b_tvalid      : in  std_logic;
        s_axis_b_tdata       : in  std_logic_vector(31 downto 0);
        m_axis_result_tvalid : out std_logic;
        m_axis_result_tdata  : out std_logic_vector(31 downto 0)
    );
    end component;
    --------------------- Local signals ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(32 - 1 downto 0);
    signal b_tvalid  : std_logic;
    signal b_tdata   : std_logic_vector(32 - 1downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(32 - 1 downto 0);
    signal din0_buf1 : std_logic_vector(32 - 1 downto 0);
    signal din1_buf1 : std_logic_vector(32 - 1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(32 - 1 downto 0);
    signal dout_r    : std_logic_vector(32 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    mulf_vitis_hls_single_precision_lat_4_u : component mulf_vitis_hls_single_precision_lat_4
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        s_axis_b_tvalid      => b_tvalid,
        s_axis_b_tdata       => b_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    b_tvalid <= '1';
    b_tdata  <= din1_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
                din1_buf1 <= din1;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.2.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity subf_vitis_hls_wrapper is
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(32 - 1 downto 0);
        din1  : in  std_logic_vector(32 - 1 downto 0);
        dout  : out std_logic_vector(32 - 1 downto 0)
    );
end entity;

architecture arch of subf_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component subf_vitis_hls_single_precision_lat_8 is
    port (
        aclk                 : in  std_logic;
        aclken               : in  std_logic;
        s_axis_a_tvalid      : in  std_logic;
        s_axis_a_tdata       : in  std_logic_vector(31 downto 0);
        s_axis_b_tvalid      : in  std_logic;
        s_axis_b_tdata       : in  std_logic_vector(31 downto 0);
        m_axis_result_tvalid : out std_logic;
        m_axis_result_tdata  : out std_logic_vector(31 downto 0)
    );
    end component;
    --------------------- Local signals ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(32 - 1 downto 0);
    signal b_tvalid  : std_logic;
    signal b_tdata   : std_logic_vector(32 - 1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(32 - 1  downto 0);
    signal din0_buf1 : std_logic_vector(32 - 1 downto 0);
    signal din1_buf1 : std_logic_vector(32 - 1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(32 - 1 downto 0);
    signal dout_r    : std_logic_vector(32 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    subf_vitis_hls_single_precision_lat_8_u : component subf_vitis_hls_single_precision_lat_8
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        s_axis_b_tvalid      => b_tvalid,
        s_axis_b_tdata       => b_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    b_tvalid <= '1';
    b_tdata  <= din1_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
                din1_buf1 <= din1;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- Double-precision wrappers: the same as the single-precision ones above,
-- with 64-bit operands and the double-precision IP cores.

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.2.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity addf_double_vitis_hls_wrapper is
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(64 - 1 downto 0);
        din1  : in  std_logic_vector(64 - 1 downto 0);
        dout  : out std_logic_vector(64 - 1 downto 0)
    );
end entity;

architecture arch of addf_double_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component addf_vitis_hls_double_precision_lat_11 is
    port (
        aclk                 : in  std_logic;
        aclken               : in  std_logic;
        s_axis_a_tvalid      : in  std_logic;
        s_axis_a_tdata       : in  std_logic_vector(63 downto 0);
        s_axis_b_tvalid      : in  std_logic;
        s_axis_b_tdata       : in  std_logic_vector(63 downto 0);
        m_axis_result_tvalid : out std_logic;
        m_axis_result_tdata  : out std_logic_vector(63 downto 0)
    );
    end component;
    --------------------- Local signal ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(64 - 1 downto 0);
    signal b_tvalid  : std_logic;
    signal b_tdata   : std_logic_vector(64 - 1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(64 - 1 downto 0);
    signal din0_buf1 : std_logic_vector(64 - 1 downto 0);
    signal din1_buf1 : std_logic_vector(64 - 1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(64 - 1 downto 0);
    signal dout_r    : std_logic_vector(64 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    addf_vitis_hls_double_precision_lat_11_u : component addf_vitis_hls_double_precision_lat_11
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        s_axis_b_tvalid      => b_tvalid,
        s_axis_b_tdata       => b_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    b_tvalid <= '1';
    b_tdata  <= din1_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
                din1_buf1 <= din1;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.2.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity cmpf_double_vitis_hls_wrapper is
    port (
        clk    : in  std_logic;
        reset  : in  std_logic;
        ce     : in  std_logic;
        din0   : in  std_logic_vector(64 - 1 downto 0);
        din1   : in  std_logic_vector(64 - 1 downto 0);
        opcode : in  std_logic_vector(4 downto 0);
        dout   : out std_logic_vector(1 - 1 downto 0)
    );
end entity;

architecture arch of cmpf_double_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component cmpf_vitis_hls_double_precision_lat_0 is
    port (
        s_axis_a_tvalid         : in  std_logic;
        s_axis_a_tdata          : in  std_logic_vector(63 downto 0);
        s_axis_b_tvalid         : in  std_logic;
        s_axis_b_tdata          : in  std_logic_vector(63 downto 0);
        s_axis_operation_tvalid : in  std_logic;
        s_axis_operation_tdata  : in  std_logic_vector(7 downto 0);
        m_axis_result_tvalid    : out std_logic;
        m_axis_result_tdata     : out std_logic_vector(7 downto 0)
    );
    end component;
    --------------------- Constant ----------------------
    -- AutoESL opcode
    constant AP_OEQ : std_logic_vector(4 downto 0) := "00001";
    constant AP_OGT : std_logic_vector(4 downto 0) := "00010";
    constant AP_OGE : std_logic_vector(4 downto 0) := "00011";
    constant AP_OLT : std_logic_vector(4 downto 0) := "00100";
    constant AP_OLE : std_logic_vector(4 downto 0) := "00101";
    constant AP_ONE : std_logic_vector(4 downto 0) := "00110";
    constant AP_UNO : std_logic_vector(4 downto 0) := "01000";
    -- FPV6 opcode
    constant OP_EQ  : std_logic_vector(7 downto 0) := "00010100";
    constant OP_GT  : std_logic_vector(7 downto 0) := "00100100";
    constant OP_GE  : std_logic_vector(7 downto 0) := "00110100";
    constant OP_LT  : std_logic_vector(7 downto 0) := "00001100";
    constant OP_LE  : std_logic_vector(7 downto 0) := "00011100";
    constant OP_NE  : std_logic_vector(7 downto 0) := "00101100";
    constant OP_UO  : std_logic_vector(7 downto 0) := "00000100";
    --------------------- Local signal ------------------
    signal a_tvalid    : std_logic;
    signal a_tdata     : std_logic_vector(63 downto 0);
    signal b_tvalid    : std_logic;
    signal b_tdata     : std_logic_vector(63 downto 0);
    signal op_tvalid   : std_logic;
    signal op_tdata    : std_logic_vector(7 downto 0);
    signal r_tvalid    : std_logic;
    signal r_tdata     : std_logic_vector(7 downto 0);
    signal din0_buf1   : std_logic_vector(64 - 1 downto 0);
    signal din1_buf1   : std_logic_vector(64 - 1 downto 0);
    signal opcode_buf1 : std_logic_vector(4 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(1 - 1 downto 0);
    signal dout_r    : std_logic_vector(1 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    cmpf_vitis_hls_double_precision_lat_0_u : component cmpf_vitis_hls_double_precision_lat_0
    port map (
        s_axis_a_tvalid         => a_tvalid,
        s_axis_a_tdata          => a_tdata,
        s_axis_b_tvalid         => b_tvalid,
        s_axis_b_tdata          => b_tdata,
        s_axis_operation_tvalid => op_tvalid,
        s_axis_operation_tdata  => op_tdata,
        m_axis_result_tvalid    => r_tvalid,
        m_axis_result_tdata     => r_tdata
    );

    --------------------- Assignment --------------------
    a_tvalid  <= '1';
    a_tdata   <= din0_buf1;
    b_tvalid  <= '1';
    b_tdata   <= din1_buf1;
    op_tvalid <= '1';
    dout_i    <= r_tdata(0 downto 0);

    --------------------- Opcode ------------------------
    process (opcode_buf1) begin
        case (opcode_buf1) is
            when AP_OEQ => op_tdata <= OP_EQ;
            when AP_OGT => op_tdata <= OP_GT;
            when AP_OGE => op_tdata <= OP_GE;
            when AP_OLT => op_tdata <= OP_LT;
            when AP_OLE => op_tdata <= OP_LE;
            when AP_ONE => op_tdata <= OP_NE;
            when AP_UNO => op_tdata <= OP_UO;
            when others => op_tdata <= OP_EQ;
        end case;
    end process;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1   <= din0;
                din1_buf1   <= din1;
                opcode_buf1 <= opcode;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity divf_double_vitis_hls_wrapper is
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(64 - 1 downto 0);
        din1  : in  std_logic_vector(64 - 1 downto 0);
        dout  : out std_logic_vector(64 - 1 downto 0)
    );
end entity;

architecture arch of divf_double_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component divf_vitis_hls_double_precision_lat_57 is
    port (
        aclk                 : in  std_logic;
        aclken               : in  std_logic;
        s_axis_a_tvalid      : in  std_logic;
        s_axis_a_tdata       : in  std_logic_vector(63 downto 0);
        s_axis_b_tvalid      : in  std_logic;
        s_axis_b_tdata       : in  std_logic_vector(63 downto 0);
        m_axis_result_tvalid : out std_logic;
        m_axis_result_tdata  : out std_logic_vector(63 downto 0)
    );
    end component;
    --------------------- Local signals ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(64 - 1 downto 0);
    signal b_tvalid  : std_logic;
    signal b_tdata   : std_logic_vector(64 - 1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(64 - 1 downto 0);
    signal din0_buf1 : std_logic_vector(64 - 1 downto 0);
    signal din1_buf1 : std_logic_vector(64 - 1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(64 - 1 downto 0);
    signal dout_r    : std_logic_vector(64 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    divf_vitis_hls_double_precision_lat_57_u : component divf_vitis_hls_double_precision_lat_57
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        s_axis_b_tvalid      => b_tvalid,
        s_axis_b_tdata       => b_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    b_tvalid <= '1';
    b_tdata  <= din1_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
                din1_buf1 <= din1;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Vivado(TM) HLS - High-Level Synthesis from C, C++ and SystemC v2019.2.1 (64-bit)
-- Copyright 1986-2019 Xilinx, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity mulf_double_vitis_hls_wrapper is
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(64 - 1 downto 0);
        din1  : in  std_logic_vector(64 - 1 downto 0);
        dout  : out std_logic_vector(64 - 1 downto 0)
    );
end entity;

architecture arch of mulf_double_vitis_hls_wrapper is
    -- The Vivado IP core. It is a component, which names no library: in
    -- synthesis, the IP core that Vivado creates is bound to it; in simulation,
    -- the simulator searches the libraries that
    -- tools/backend/vivado-ip/generate-ip-cores.sh compiles.
    component mulf_vitis_hls_double_precision_lat_13 is
    port (
        aclk                 : in  std_logic;
        aclken               : in  std_logic;
        s_axis_a_tvalid      : in  std_logic;
        s_axis_a_tdata       : in  std_logic_vector(63 downto 0);
        s_axis_b_tvalid      : in  std_logic;
        s_axis_b_tdata       : in  std_logic_vector(63 downto 0);
        m_axis_result_tvalid : out std_logic;
        m_axis_result_tdata  : out std_logic_vector(63 downto 0)
    );
    end component;
    --------------------- Local signals ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(64 - 1 downto 0);
    signal b_tvalid  : std_logic;
    signal b_tdata   : std_logic_vector(64 - 1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(64 - 1 downto 0);
    signal din0_buf1 : std_logic_vector(64 - 1 downto 0);
    signal din1_buf1 : std_logic_vector(64 - 1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(64 - 1 downto 0);
    signal dout_r    : std_logic_vector(64 - 1 downto 0);
begin
    --------------------- Instantiation -----------------
    mulf_vitis_hls_double_precision_lat_13_u : component mulf_vitis_hls_double_precision_lat_13
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        s_axis_b_tvalid      => b_tvalid,
        s_axis_b_tdata       => b_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    b_tvalid <= '1';
    b_tdata  <= din1_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
                din1_buf1 <= din1;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- Conversion wrappers: generated by Vitis HLS 2025.2.1 for a 4 ns clock, with
-- the IP cores renamed to those of tools/backend/vivado-ip/ip-cores.

-- ==============================================================
-- Generated by Vitis HLS v2025.2.1
-- Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
-- Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity sitofp_vitis_hls_wrapper is
    generic (
        ID         : integer := 1;
        NUM_STAGE  : integer := 3;
        din0_WIDTH : integer := 32;
        dout_WIDTH : integer := 32
    );
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(din0_WIDTH-1 downto 0);
        dout  : out std_logic_vector(dout_WIDTH-1 downto 0)
    );
end entity;

architecture arch of sitofp_vitis_hls_wrapper is
attribute DowngradeIPIdentifiedWarnings : string;
attribute DowngradeIPIdentifiedWarnings of arch: architecture is "yes";
    --------------------- Component ---------------------
    component sitofp_vitis_hls_single_precision_lat_5 is
        port (
            aclk                 : in  std_logic;
            aclken               : in  std_logic;
            s_axis_a_tvalid      : in  std_logic;
            s_axis_a_tdata       : in  std_logic_vector(din0_WIDTH-1 downto 0);
            m_axis_result_tvalid : out std_logic;
            m_axis_result_tdata  : out std_logic_vector(dout_WIDTH-1 downto 0)
        );
    end component;
    --------------------- Local signal ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(din0_WIDTH-1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(dout_WIDTH-1 downto 0);
    signal din0_buf1 : std_logic_vector(din0_WIDTH-1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(dout_WIDTH-1 downto 0);
    signal dout_r    : std_logic_vector(dout_WIDTH-1 downto 0);
begin
    --------------------- Instantiation -----------------
    sitofp_vitis_hls_single_precision_lat_5_u : component sitofp_vitis_hls_single_precision_lat_5
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Generated by Vitis HLS v2025.2.1
-- Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
-- Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity uitofp_vitis_hls_wrapper is
    generic (
        ID         : integer := 1;
        NUM_STAGE  : integer := 3;
        din0_WIDTH : integer := 32;
        dout_WIDTH : integer := 32
    );
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(din0_WIDTH-1 downto 0);
        dout  : out std_logic_vector(dout_WIDTH-1 downto 0)
    );
end entity;

architecture arch of uitofp_vitis_hls_wrapper is
attribute DowngradeIPIdentifiedWarnings : string;
attribute DowngradeIPIdentifiedWarnings of arch: architecture is "yes";
    --------------------- Component ---------------------
    component uitofp_vitis_hls_single_precision_lat_5 is
        port (
            aclk                 : in  std_logic;
            aclken               : in  std_logic;
            s_axis_a_tvalid      : in  std_logic;
            s_axis_a_tdata       : in  std_logic_vector(din0_WIDTH-1 downto 0);
            m_axis_result_tvalid : out std_logic;
            m_axis_result_tdata  : out std_logic_vector(dout_WIDTH-1 downto 0)
        );
    end component;
    --------------------- Local signal ------------------
    signal aclk      : std_logic;
    signal aclken    : std_logic;
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(din0_WIDTH-1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(dout_WIDTH-1 downto 0);
    signal din0_buf1 : std_logic_vector(din0_WIDTH-1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(dout_WIDTH-1 downto 0);
    signal dout_r    : std_logic_vector(dout_WIDTH-1 downto 0);
begin
    --------------------- Instantiation -----------------
    uitofp_vitis_hls_single_precision_lat_5_u : component uitofp_vitis_hls_single_precision_lat_5
    port map (
        aclk                 => aclk,
        aclken               => aclken,
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    aclk     <= clk;
    aclken   <= ce_r;
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Generated by Vitis HLS v2025.2.1
-- Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
-- Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity extf_vitis_hls_wrapper is
    generic (
        ID         : integer := 1;
        NUM_STAGE  : integer := 2;
        din0_WIDTH : integer := 32;
        dout_WIDTH : integer := 64
    );
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(din0_WIDTH-1 downto 0);
        dout  : out std_logic_vector(dout_WIDTH-1 downto 0)
    );
end entity;

architecture arch of extf_vitis_hls_wrapper is
attribute DowngradeIPIdentifiedWarnings : string;
attribute DowngradeIPIdentifiedWarnings of arch: architecture is "yes";
    --------------------- Component ---------------------
    component extf_vitis_hls_single_to_double_precision_lat_0 is
        port (
            s_axis_a_tvalid      : in  std_logic;
            s_axis_a_tdata       : in  std_logic_vector(din0_WIDTH-1 downto 0);
            m_axis_result_tvalid : out std_logic;
            m_axis_result_tdata  : out std_logic_vector(dout_WIDTH-1 downto 0)
        );
    end component;
    --------------------- Local signal ------------------
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(din0_WIDTH-1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(dout_WIDTH-1 downto 0);
    signal din0_buf1 : std_logic_vector(din0_WIDTH-1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(dout_WIDTH-1 downto 0);
    signal dout_r    : std_logic_vector(dout_WIDTH-1 downto 0);
begin
    --------------------- Instantiation -----------------
    extf_vitis_hls_single_to_double_precision_lat_0_u : component extf_vitis_hls_single_to_double_precision_lat_0
    port map (
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;

-- ==============================================================
-- Generated by Vitis HLS v2025.2.1
-- Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
-- Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
-- ==============================================================
Library ieee;
use ieee.std_logic_1164.all;

entity truncf_vitis_hls_wrapper is
    generic (
        ID         : integer := 1;
        NUM_STAGE  : integer := 2;
        din0_WIDTH : integer := 64;
        dout_WIDTH : integer := 32
    );
    port (
        clk   : in  std_logic;
        reset : in  std_logic;
        ce    : in  std_logic;
        din0  : in  std_logic_vector(din0_WIDTH-1 downto 0);
        dout  : out std_logic_vector(dout_WIDTH-1 downto 0)
    );
end entity;

architecture arch of truncf_vitis_hls_wrapper is
attribute DowngradeIPIdentifiedWarnings : string;
attribute DowngradeIPIdentifiedWarnings of arch: architecture is "yes";
    --------------------- Component ---------------------
    component truncf_vitis_hls_double_to_single_precision_lat_0 is
        port (
            s_axis_a_tvalid      : in  std_logic;
            s_axis_a_tdata       : in  std_logic_vector(din0_WIDTH-1 downto 0);
            m_axis_result_tvalid : out std_logic;
            m_axis_result_tdata  : out std_logic_vector(dout_WIDTH-1 downto 0)
        );
    end component;
    --------------------- Local signal ------------------
    signal a_tvalid  : std_logic;
    signal a_tdata   : std_logic_vector(din0_WIDTH-1 downto 0);
    signal r_tvalid  : std_logic;
    signal r_tdata   : std_logic_vector(dout_WIDTH-1 downto 0);
    signal din0_buf1 : std_logic_vector(din0_WIDTH-1 downto 0);
    signal ce_r      : std_logic;
    signal dout_i    : std_logic_vector(dout_WIDTH-1 downto 0);
    signal dout_r    : std_logic_vector(dout_WIDTH-1 downto 0);
begin
    --------------------- Instantiation -----------------
    truncf_vitis_hls_double_to_single_precision_lat_0_u : component truncf_vitis_hls_double_to_single_precision_lat_0
    port map (
        s_axis_a_tvalid      => a_tvalid,
        s_axis_a_tdata       => a_tdata,
        m_axis_result_tvalid => r_tvalid,
        m_axis_result_tdata  => r_tdata
    );

    --------------------- Assignment --------------------
    a_tvalid <= '1';
    a_tdata  <= din0_buf1;
    dout_i   <= r_tdata;

    --------------------- Input buffer ------------------
    process (clk) begin
        if clk'event and clk = '1' then
            if ce = '1' then
                din0_buf1 <= din0;
            end if;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            ce_r <= ce;
        end if;
    end process;

    process (clk) begin
        if clk'event and clk = '1' then
            if ce_r = '1' then
                dout_r <= dout_i;
            end if;
        end if;
    end process;

    dout <= dout_i when ce_r = '1' else dout_r;
end architecture;
