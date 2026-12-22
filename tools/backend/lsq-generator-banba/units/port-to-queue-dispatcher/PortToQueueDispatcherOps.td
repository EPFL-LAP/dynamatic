#ifndef BANBA_PORT_TO_QUEUE_DISPATCHER_OPS_TD
#define BANBA_PORT_TO_QUEUE_DISPATCHER_OPS_TD

def Banba_PortDecodeOp : CallerParamUnit<"port_decode"> {
  let arguments = (ins
      ArrayInt:$entry_port_idx,
      I32Attr:$num_ports);
  let results = (outs
      AnyTypeOf<[Int, ArrayInt]>:$entry_port_idx_one_hot);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "PortDecode:",
        "converts the port index of each entry to a one-hot value.",
        "Bit p of the one-hot value of an entry is 1",
        "when the port index of the entry is p."};
  }];
}

def Banba_PayloadMuxOp : CallerParamUnit<"payload_mux"> {
  let arguments = (ins
      ArrayInt:$port_payload,
      AnyTypeOf<[Int, ArrayInt]>:$entry_port_idx_one_hot);
  let results = (outs
      ArrayInt:$entry_payload);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "PayloadMux:",
        "for each entry in the queue,",
        "multiplex between the payloads incoming at each port"};
  }];
}

def Banba_WantsPortPayloadOp
    : CallerParamUnit<"wants_port_payload",
                      [AllTypesMatch<["entry_port_idx_one_hot",
                                      "entry_wants_port_payload"]>]> {
  let arguments = (ins
      AnyTypeOf<[Int, ArrayInt]>:$entry_port_idx_one_hot,
      Int:$entry_payload_missing);
  let results = (outs
      AnyTypeOf<[Int, ArrayInt]>:$entry_wants_port_payload);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "WantsPortPayload:",
        "makes a per-port ready signal from each queue entry,",
        "for whether the entry is missing a payload",
        "and wants it from that port"};
  }];
}

def Banba_HandshakeTransferOp
    : CallerParamUnit<"handshake_transfer",
                      [AllTypesMatch<["entry_wants_port_payload",
                                      "entry_wants_valid_payload"]>,
                       AllTypesMatch<["port_valid", "port_ready"]>]> {
  let arguments = (ins
      AnyTypeOf<[Int, ArrayInt]>:$entry_wants_port_payload,
      Int:$port_valid);
  let results = (outs
      Int:$port_ready,
      AnyTypeOf<[Int, ArrayInt]>:$entry_wants_valid_payload);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "HandshakeTransfer:",
        "or-reduces the per-entry signal of",
        "'wants a payload for port x'",
        "to get a ready signal for that payload for port x.",
        "Also generates an output of",
        "'wants a payload for port x and port x is valid'",
        "which is used in transferring data",
        "from ports to queue entries"};
  }];
}

def Banba_ArbitrationOp
    : CallerParamUnit<"arbitration",
                      [AllTypesMatch<["queue_head_one_hot",
                                      "entries_getting_payload"]>]> {
  let arguments = (ins
      AnyTypeOf<[Int, ArrayInt]>:$entry_wants_valid_payload,
      Int:$queue_head_one_hot);
  let results = (outs
      Int:$entries_getting_payload);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Arbitration:",
        "write-enable the oldest entry waiting on each port",
        "(CyclicPriorityMasking per port column).",
        "Each port picks one entry,",
        "and the picks of the ports are OR-ed together."};
  }];
}

def BanbaShared_StAddrDispatcherOp
    : ConfigParamUnit<"shared.st_addr_dispatcher"> {
  let cppNamespace = "::banba::shared";

  let arguments = (ins
      ArrayInt:$port_payload,
      Int:$port_valid,
      Int:$entry_is_allocated,
      Int:$entry_payload_valid,
      Int:$queue_head_one_hot,
      ArrayInt:$entry_port_idx);
  let results = (outs
      Int:$port_ready,
      ArrayInt:$entry_payload,
      Int:$entries_getting_payload);

  let extraClassDeclaration = [{
    static constexpr StringRef ModComment[] = {
        "Port-to-queue dispatcher:",
        "routes each port's incoming payload to",
        "the oldest waiting queue entry assigned to that port."};

    static SmallVector<Type>
    getExpectedOperandTypes(ArchConfigAttr archConfig,
                            KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned numStPorts = kernelConfig.getNumStPorts();
      unsigned stPortIdxWidth = kernelConfig.getStPortIdxWidth();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Array(numStPorts, addrWidth),     // port_payload
              t.Int(numStPorts),                  // port_valid
              t.Int(stQDepth),                    // entry_is_allocated
              t.Int(stQDepth),                    // entry_payload_valid
              t.Int(stQDepth),                    // queue_head_one_hot
              t.Array(stQDepth, stPortIdxWidth)}; // entry_port_idx
    }

    static SmallVector<Type>
    getExpectedResultTypes(ArchConfigAttr archConfig,
                           KernelConfigAttr kernelConfig) {
      Types t(kernelConfig.getContext());
      unsigned stQDepth = archConfig.getStQDepth();
      unsigned numStPorts = kernelConfig.getNumStPorts();
      unsigned addrWidth = kernelConfig.getAddrWidth();
      return {t.Int(numStPorts),             // port_ready
              t.Array(stQDepth, addrWidth),  // entry_payload
              t.Int(stQDepth)};              // entries_getting_payload
    }
  }];
}

#endif // BANBA_PORT_TO_QUEUE_DISPATCHER_OPS_TD
