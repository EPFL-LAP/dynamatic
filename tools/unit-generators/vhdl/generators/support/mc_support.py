def generate_read_memory_arbiter(name, params):
    arbiter_size = params["arbiter_size"] if "arbiter_size" in params else 2
    addr_bitwidth = params["addr_bitwidth"] if "addr_bitwidth" in params else 32
    data_bitwidth = params["data_bitwidth"] if "data_bitwidth" in params else 32

    priority_name = f"{name}_priority"
    addressing_name = f"{name}_addressing"
    addressReady_name = f"{name}_addressReady"
    data_name = f"{name}_data"

    dependencies = \
        _generate_read_priority(priority_name, arbiter_size) + \
        _generate_read_address_mux(addressing_name, arbiter_size, addr_bitwidth) + \
        _generate_read_address_ready(addressReady_name, arbiter_size) + \
        _generate_read_data_signals(data_name, arbiter_size, data_bitwidth)

    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types.all;

-- Entity of read_memory_arbiter
entity {name} is
  port (
    rst : in std_logic;
    clk : in std_logic;
    --- interface to previous
    pValid     : in  std_logic_vector({arbiter_size} - 1 downto 0); -- read requests
    ready      : out std_logic_vector({arbiter_size} - 1 downto 0); -- ready to process read
    address_in : in  data_array({arbiter_size} - 1 downto 0)({addr_bitwidth} - 1 downto 0);
    ---interface to next
    nReady   : in  std_logic_vector({arbiter_size} - 1 downto 0); -- next component can accept data
    valid    : out std_logic_vector({arbiter_size} - 1 downto 0); -- sending data to next component
    data_out : out data_array({arbiter_size} - 1 downto 0)({data_bitwidth} - 1 downto 0); -- data to next components

    ---interface to memory
    read_enable      : out std_logic;
    read_address     : out std_logic_vector({addr_bitwidth} - 1 downto 0);
    data_from_memory : in  std_logic_vector({data_bitwidth} - 1 downto 0));

end entity;
"""

    architecture = f"""
-- Architecture of read_memory_arbiter
architecture arch of {name} is
  signal priorityOut : std_logic_vector({arbiter_size} - 1 downto 0);

begin

  priority : entity work.{priority_name}
    port map(
      req          => pValid,
      data_ready   => nReady,
      priority_out => priorityOut
    );

  addressing : entity work.{addressing_name}
    port map(
      sel      => priorityOut,
      addr_in  => address_in,
      addr_out => read_address
    );

  addressReady : entity work.{addressReady_name}
    port map(
      sel    => priorityOut,
      nReady => nReady,
      ready  => ready
    );

  data : entity work.{data_name}
    port map(
      rst       => rst,
      clk       => clk,
      sel       => priorityOut,
      read_data => data_from_memory,
      out_data  => data_out,
      valid     => valid,
      nReady    => nReady
    );

  process (priorityOut) is
    variable read_en_var : std_logic;
  begin
    read_en_var := '0';
    for I in 0 to {arbiter_size} - 1 loop
      read_en_var := read_en_var or priorityOut(I);
    end loop;
    read_enable <= read_en_var;
  end process;

end architecture;
"""

    return dependencies + entity + architecture


def generate_write_memory_arbiter(name, params):
    arbiter_size = params["arbiter_size"] if "arbiter_size" in params else 2
    addr_bitwidth = params["addr_bitwidth"] if "addr_bitwidth" in params else 32
    data_bitwidth = params["data_bitwidth"] if "data_bitwidth" in params else 32

    priority_name = f"{name}_priority"
    addressing_name = f"{name}_addressing"
    addressReady_name = f"{name}_addressReady"
    data_name = f"{name}_data"

    dependencies = \
        _generate_write_priority(priority_name, arbiter_size) + \
        _generate_write_address_mux(addressing_name, arbiter_size, addr_bitwidth) + \
        _generate_write_address_ready(addressReady_name, arbiter_size) + \
        _generate_write_data_signals(data_name, arbiter_size, data_bitwidth)

    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types.all;

-- Entity of write_memory_arbiter
entity {name} is
  port (
    rst : in std_logic;
    clk : in std_logic;
    --- interface to previous
    pValid     : in  std_logic_vector({arbiter_size} - 1 downto 0); --write requests
    ready      : out std_logic_vector({arbiter_size} - 1 downto 0); -- ready
    address_in : in  data_array({arbiter_size} - 1 downto 0)({addr_bitwidth} - 1 downto 0);
    data_in    : in  data_array({arbiter_size} - 1 downto 0)({data_bitwidth} - 1 downto 0); -- data from previous that want to write

    ---interface to next
    nReady : in  std_logic_vector({arbiter_size} - 1 downto 0); -- next component can continue after write
    valid  : out std_logic_vector({arbiter_size} - 1 downto 0); --sending write confirmation to next component

    ---interface to memory
    write_enable   : out std_logic;
    enable         : out std_logic;
    write_address  : out std_logic_vector({addr_bitwidth} - 1 downto 0);
    data_to_memory : out std_logic_vector({data_bitwidth} - 1 downto 0)
  );

end entity;
"""

    architecture = f"""
-- Architecture of write_memory_arbiter
architecture arch of {name} is
  signal priorityOut : std_logic_vector({arbiter_size} - 1 downto 0);

begin

  priority : entity work.{priority_name}
    port map(
      req          => pValid,
      data_ready   => nReady,
      priority_out => priorityOut
    );

  addressing : entity work.{addressing_name}
    port map(
      sel      => priorityOut,
      addr_in  => address_in,
      addr_out => write_address
    );

  addressReady : entity work.{addressReady_name}
    port map(
      sel    => priorityOut,
      nReady => nReady,
      ready  => ready
    );
  data : entity work.{data_name}
    port map(
      rst        => rst,
      clk        => clk,
      sel        => priorityOut,
      write_data => data_to_memory,
      in_data    => data_in,
      valid      => valid
    );

  process (priorityOut) is
    variable write_en_var : std_logic;
  begin
    write_en_var := '0';
    for I in 0 to {arbiter_size} - 1 loop
      write_en_var := write_en_var or priorityOut(I);
    end loop;
    write_enable <= write_en_var;
    enable       <= write_en_var;
  end process;
end architecture;
"""

    return dependencies + entity + architecture


def generate_mc_control(name):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- Entity of mc_control
entity {name} is
  port (
    clk : in std_logic;
    rst : in std_logic;
    -- start input control
    memStart_valid : in  std_logic;
    memStart_ready : out std_logic;
    -- end output control
    memEnd_valid : out std_logic;
    memEnd_ready : in  std_logic;
    -- "no more requests" input control
    ctrlEnd_valid : in  std_logic;
    ctrlEnd_ready : out std_logic;
    -- all requests completed
    allRequestsDone : in std_logic
  );
end entity;
"""

    architecture = f"""
-- Architecture of mc_control
architecture arch of {name} is
  type fsm_state_t is (
    IDLE,
    RUNNING
  );
  signal fsm_q : fsm_state_t := IDLE;
  signal no_more_requests_q : std_logic := '0';
  signal function_return : std_logic := '0';

  signal fsm_running : std_logic;
begin

  fsm_running <= '1' when fsm_q = RUNNING else '0';

  -- Function is returning if:
  -- 1. There are no more requests (from the circuit)
  -- 2. All pending requests are done (from the controller's counter)
  -- 3. MemEnd pin is ready
  -- 4. The function is running
  function_return <= no_more_requests_q and allRequestsDone and memEnd_ready and fsm_running;

  -- We can start the memory only if it is not started yet (IDLE).
  -- During the IDLE state, it can always start.
  memStart_ready <= '1' when fsm_q = IDLE else '0';

  -- The memory is okay to return if:
  -- 1. There is no more requests
  -- 2. All pending requests are done
  memEnd_valid <= no_more_requests_q and allRequestsDone and fsm_running;

  -- We can accept that a control end once per function execution.
  -- It cannot accept it again before we return.
  ctrlEnd_ready <= not no_more_requests_q;

  process (clk)
  begin
    if rising_edge(clk) then
      if (rst = '1') then
        fsm_q <= IDLE;
      else
        if (fsm_q = IDLE) then
          if (memStart_valid = '1') then
            fsm_q <= RUNNING;
          end if;
        elsif (function_return = '1') then
          fsm_q <= IDLE;
        end if;
      end if;
    end if;
  end process;

  process (clk)
  begin
    if rising_edge(clk) then
      if (rst = '1') then
        no_more_requests_q <= '0';
      else
        if (function_return = '1') then
          no_more_requests_q <= '0';
        elsif (ctrlEnd_valid = '1') then
          no_more_requests_q <= '1';
        end if;
      end if;
    end if;
  end process;

end architecture;
"""

    return entity + architecture


def _generate_read_address_mux(name, arbiter_size, addr_bitwidth):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types.all;

-- Entity of read_address_mux
entity {name} is
  port (
    sel      : in  std_logic_vector({arbiter_size} - 1 downto 0);
    addr_in  : in  data_array({arbiter_size} - 1 downto 0)({addr_bitwidth} - 1 downto 0);
    addr_out : out std_logic_vector({addr_bitwidth} - 1 downto 0)
  );
end entity;
"""

    architecture = f"""
-- Architecture of read_address_mux
architecture arch of {name} is
begin
  process (sel, addr_in)
    variable addr_out_var : std_logic_vector({addr_bitwidth} - 1 downto 0);
  begin
    -- Defaulting to the first port is safe: when no port is selected, the
    -- memory is not enabled and ignores the address.
    addr_out_var := addr_in(0);
    for I in 0 to {arbiter_size} - 1 loop
      if (sel(I) = '1') then
        addr_out_var := addr_in(I);
      end if;
    end loop;
    addr_out <= addr_out_var;
  end process;
end architecture;
"""

    return entity + architecture


def _generate_read_address_ready(name, arbiter_size):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- Entity of read_address_ready
entity {name} is
  port (
    sel    : in  std_logic_vector({arbiter_size} - 1 downto 0);
    nReady : in  std_logic_vector({arbiter_size} - 1 downto 0);
    ready  : out std_logic_vector({arbiter_size} - 1 downto 0)
  );
end entity;
"""

    architecture = f"""
-- Architecture of read_address_ready
architecture arch of {name} is
begin
  GEN1 : for I in 0 to {arbiter_size} - 1 generate
    ready(I) <= nReady(I) and sel(I);
  end generate GEN1;
end architecture;
"""

    return entity + architecture


def _generate_read_data_signals(name, arbiter_size, data_bitwidth):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types.all;

-- Entity of read_data_signals
entity {name} is
  port (
    rst       : in  std_logic;
    clk       : in  std_logic;
    sel       : in  std_logic_vector({arbiter_size} - 1 downto 0);
    read_data : in  std_logic_vector({data_bitwidth} - 1 downto 0);
    out_data  : out data_array({arbiter_size} - 1 downto 0)({data_bitwidth} - 1 downto 0);
    valid     : out std_logic_vector({arbiter_size} - 1 downto 0);
    nReady    : in  std_logic_vector({arbiter_size} - 1 downto 0)
  );
end entity;
"""

    architecture = f"""
-- Architecture of read_data_signals
architecture arch of {name} is
  signal sel_prev : std_logic_vector({arbiter_size} - 1 downto 0);
  signal out_reg  : data_array({arbiter_size} - 1 downto 0)({data_bitwidth} - 1 downto 0);
begin

  process (clk) is
  begin
    if (rising_edge(clk)) then
      if (rst = '1') then
        for I in 0 to {arbiter_size} - 1 loop
          valid(I)    <= '0';
          sel_prev(I) <= '0';
        end loop;
      else
        for I in 0 to {arbiter_size} - 1 loop
          sel_prev(I) <= sel(I);
          if (sel(I) = '1') then
            valid(I) <= '1'; --or not nReady(I); -- just sel(I) ??
            --sel_prev(I) <= '1';
          else
            if (nReady(I) = '1') then
              valid(I) <= '0';
              ---sel_prev(I) <= '0';
            end if;
          end if;
        end loop;
      end if;
    end if;
  end process;

  process (clk) is
  begin
    if (rising_edge(clk)) then
      if (rst = '1') then
        for I in 0 to {arbiter_size} - 1 loop
          out_reg(I) <= (others => '0');
        end loop;
      else
        for I in 0 to {arbiter_size} - 1 loop
          if (sel_prev(I) = '1') then
            out_reg(I) <= read_data;
          end if;
        end loop;
      end if;
    end if;
  end process;

  process (read_data, sel_prev, out_reg) is
  begin
    for I in 0 to {arbiter_size} - 1 loop
      -- A single port needs no copy of the read data: the next read only starts
      -- when the consumer is ready, and the memory keeps its output until then.
      if (sel_prev(I) = '1' or {arbiter_size} = 1) then
        out_data(I) <= read_data;
      else
        out_data(I) <= out_reg(I);
      end if;
    end loop;
  end process;

end architecture;
"""

    return entity + architecture


def _generate_read_priority(name, arbiter_size):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- Entity of read_priority
entity {name} is
  port (
    req          : in  std_logic_vector({arbiter_size} - 1 downto 0); -- read requests (pValid signals)
    data_ready   : in  std_logic_vector({arbiter_size} - 1 downto 0); -- ready from next
    priority_out : out std_logic_vector({arbiter_size} - 1 downto 0) -- priority function output
  );
end entity;
"""

    architecture = f"""
-- Architecture of read_priority
architecture arch of {name} is
begin
  process (req, data_ready)
    variable prio_req : std_logic;
  begin
    -- the first index I such that (req(I) and data_ready(I) = '1') is '1', others are '0'
    priority_out(0) <= req(0) and data_ready(0);
    prio_req := req(0) and data_ready(0);
    for I in 1 to {arbiter_size} - 1 loop
      priority_out(I) <= (not prio_req) and req(I) and data_ready(I);
      prio_req := prio_req or (req(I) and data_ready(I));
    end loop;
  end process;
end architecture;
"""

    return entity + architecture


def _generate_write_address_mux(name, arbiter_size, addr_bitwidth):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types.all;

-- Entity of write_address_mux
entity {name} is
  port (
    sel      : in  std_logic_vector({arbiter_size} - 1 downto 0);
    addr_in  : in  data_array({arbiter_size} - 1 downto 0)({addr_bitwidth} - 1 downto 0);
    addr_out : out std_logic_vector({addr_bitwidth} - 1 downto 0)
  );
end entity;
"""

    architecture = f"""
-- Architecture of write_address_mux
architecture arch of {name} is
begin
  process (sel, addr_in)
    variable addr_out_var : std_logic_vector({addr_bitwidth} - 1 downto 0);
  begin
    -- Defaulting to the first port is safe: when no port is selected, the
    -- memory is not enabled and ignores the address.
    addr_out_var := addr_in(0);
    for I in 0 to {arbiter_size} - 1 loop
      if (sel(I) = '1') then
        addr_out_var := addr_in(I);
      end if;
    end loop;
    addr_out <= addr_out_var;
  end process;
end architecture;
"""

    return entity + architecture


def _generate_write_address_ready(name, arbiter_size):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- Entity of write_address_ready
entity {name} is
  port (
    sel    : in  std_logic_vector({arbiter_size} - 1 downto 0);
    nReady : in  std_logic_vector({arbiter_size} - 1 downto 0);
    ready  : out std_logic_vector({arbiter_size} - 1 downto 0)
  );

end entity;
"""

    architecture = f"""
-- Architecture of write_address_ready
architecture arch of {name} is

begin

  GEN1 : for I in 0 to {arbiter_size} - 1 generate
    ready(I) <= nReady(I) and sel(I);
  end generate GEN1;

end architecture;
"""

    return entity + architecture


def _generate_write_data_signals(name, arbiter_size, data_bitwidth):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types.all;

-- Entity of write_data_signals
entity {name} is
  port (
    rst        : in  std_logic;
    clk        : in  std_logic;
    sel        : in  std_logic_vector({arbiter_size} - 1 downto 0);
    write_data : out std_logic_vector({data_bitwidth} - 1 downto 0);
    in_data    : in  data_array({arbiter_size} - 1 downto 0)({data_bitwidth} - 1 downto 0);
    valid      : out std_logic_vector({arbiter_size} - 1 downto 0)
  );

end entity;
"""

    architecture = f"""
-- Architecture of write_data_signals
architecture arch of {name} is

begin

  process (sel, in_data)
    variable data_out_var : std_logic_vector({data_bitwidth} - 1 downto 0);
  begin
    -- Defaulting to the first port is safe: when no port is selected, the
    -- memory is not enabled and ignores the data.
    data_out_var := in_data(0);

    for I in 0 to {arbiter_size} - 1 loop
      if (sel(I) = '1') then
        data_out_var := in_data(I);
      end if;
    end loop;
    write_data <= data_out_var;
  end process;

  process (clk) is
  begin
    if (rising_edge(clk)) then
      if (rst = '1') then
        for I in 0 to {arbiter_size} - 1 loop
          valid(I) <= '0';
        end loop;
      else
        for I in 0 to {arbiter_size} - 1 loop
          valid(I) <= sel(I);
        end loop;
      end if;
    end if;
  end process;
end architecture;
"""

    return entity + architecture


def _generate_write_priority(name, arbiter_size):
    entity = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- Entity of write_priority
entity {name} is
  port (
    req          : in  std_logic_vector({arbiter_size} - 1 downto 0);
    data_ready   : in  std_logic_vector({arbiter_size} - 1 downto 0);
    priority_out : out std_logic_vector({arbiter_size} - 1 downto 0)
  );
end entity;
"""

    architecture = f"""
-- Architecture of write_priority
architecture arch of {name} is

begin

  process (data_ready, req)
    variable prio_req : std_logic;

  begin
    -- the first index I such that (req(I) and data_ready(I) = '1') is '1', others are '0'
    priority_out(0) <= req(0) and data_ready(0);
    prio_req := req(0) and data_ready(0);

    for I in 1 to {arbiter_size} - 1 loop
      priority_out(I) <= (not prio_req) and req(I) and data_ready(I);
      prio_req := prio_req or (req(I) and data_ready(I));
    end loop;
  end process;
end architecture;
"""

    return entity + architecture
