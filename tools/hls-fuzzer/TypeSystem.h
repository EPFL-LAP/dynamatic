#ifndef DYNAMATIC_HLS_FUZZER_TYPE_SYSTEM_GUIDED_GENERATOR
#define DYNAMATIC_HLS_FUZZER_TYPE_SYSTEM_GUIDED_GENERATOR

#include "AST.h"
#include "Randomly.h"
#include "Utils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/FunctionExtras.h"
#include "llvm/ADT/STLForwardCompat.h"

#include <algorithm>
#include <any>
#include <vector>

namespace dynamatic::gen {

/// Opaque wrapper which type-erases a context used during type checking.
/// It allows users of 'AbstractTypeSystem' to pass contexts around between
/// methods without needing to know the real context type used by the underlying
/// type system.
///
/// We call the type opaque since it does not implement any behavior based
/// on the contained context beyond being able to pass it around.
/// For an explanation of contexts, see the doc string for 'TypeSystem'.
class OpaqueContext {
public:
  /// Constructs an empty opaque context.
  /// 'data()' is guaranteed to return nullptr in this case.
  OpaqueContext() = default;

  template <typename TypingContext,
            std::enable_if_t<!std::is_same_v<
                OpaqueContext, std::decay_t<TypingContext>>> * = nullptr>
  explicit OpaqueContext(TypingContext &&context) {
    if constexpr (sizeof(Derived<std::decay_t<TypingContext>>) <=
                  SMALL_BUFFER_OPT_BYTES) {
      // Small object optimization.
      auto &container = storage.emplace<Container>();
      new (container.storage.data()) Derived<std::decay_t<TypingContext>>(
          std::forward<TypingContext>(context));
    } else {
      storage.emplace<0>(std::make_unique<Derived<std::decay_t<TypingContext>>>(
          std::forward<TypingContext>(context)));
    }
  }

  /// Casts this 'OpaqueContext' to 'TypingContext'.
  /// It is undefined behaviour if this wasn't constructed with an instance of
  /// 'TypingContext'.
  template <typename TypingContext>
  const TypingContext &cast() const & {
    assert(data() != nullptr);
    return *reinterpret_cast<const TypingContext *>(data());
  }

  template <typename TypingContext>
  TypingContext &&cast() && {
    assert(data() != nullptr);
    return std::move(*reinterpret_cast<TypingContext *>(data()));
  }

  // Enable noop casts to 'OpaqueContext'.
  template <>
  const OpaqueContext &cast<OpaqueContext>() const & {
    return *this;
  }

  /// Returns an opaque internal pointer to the storage.
  /// The pointer can be 'reinterpret_cast'ed to the correct object type that
  /// the 'OpaqueContext' was constructed with.
  const void *data() const {
    return std::visit(
        [](auto &&arg) -> const void * {
          const Base *base = arg.get();
          if (!base)
            return nullptr;

          return base->pointer();
        },
        storage);
  }

  void *data() {
    return const_cast<void *>(static_cast<const OpaqueContext *>(this)->data());
  }

private:
  struct Base {
    virtual ~Base() = default;

    virtual void moveInto(void *destination) const = 0;

    virtual const void *pointer() const = 0;
  };

  template <typename T>
  struct Derived final : Base {
    T data;

    explicit Derived(T &&data) : data(std::move(data)) {}
    explicit Derived(const T &data) : data(data) {}

    void moveInto(void *destination) const override {
      new (destination) Derived(std::move(data));
    }

    const void *pointer() const override {
      return reinterpret_cast<const void *>(&data);
    }
  };

  constexpr static std::size_t SMALL_BUFFER_OPT_BYTES = 24;

  /// Container object for small object optimization.
  struct Container {
    alignas(std::max_align_t)
        std::array<std::byte, SMALL_BUFFER_OPT_BYTES> storage{};

    const Base *get() const {
      return reinterpret_cast<const Base *>(storage.data());
    }

    Container() = default;

    ~Container() { get()->~Base(); }

    Container(Container &&rhs) noexcept { rhs.get()->moveInto(storage.data()); }

    Container &operator=(Container &&rhs) noexcept {
      get()->~Base();
      rhs.get()->moveInto(storage.data());
      return *this;
    }
  };

  std::variant<std::unique_ptr<Base>, Container> storage;
};

/// Sentinel value representing a dependency on the input context.
constexpr std::size_t INPUT_DEPENDENCY = -1;

/// Marks a dependency as weak. This is a noop for 'INPUT_DEPENDENCY' as it
/// cannot be weak.
/// See the 'TypeSystem' documentation for what 'weak' means.
constexpr std::size_t weak(std::size_t dependency) {
  // We use the top bit being set as an encoding for a dependency being weak.
  // Since 'INPUT_DEPENDENCY' is encoded as all 1s, this operation is also a
  // noop for 'INPUT_DEPENDENCY'.
  return dependency | (1ull << (std::numeric_limits<std::size_t>::digits - 1));
}

/// Returns true if 'dependency' is weak.
/// See the 'TypeSystem' documentation for what 'weak' means.
constexpr bool isWeak(std::size_t dependency) {
  return dependency != INPUT_DEPENDENCY && weak(dependency) == dependency;
}

/// If 'dependency' is weak, then it returns the original non-weak dependency.
/// Otherwise, returns 'dependency'.
/// See the 'TypeSystem' documentation for what 'weak' means.
constexpr std::size_t unwrapWeak(std::size_t dependency) {
  if (dependency == INPUT_DEPENDENCY)
    return INPUT_DEPENDENCY;

  return dependency & ~weak(0);
}

template <typename ASTNode>
class OpaqueTransferFn;

template <typename ASTNode>
class OpaqueOutputTransferFn;

/// Class responsible for telling the generator how to calculate the input
/// 'TypingContext' for a given subelement of 'ASTNode'.
/// The subelement whose input-context we are calculating for is given by its
/// position within 'TransferFnArray'. See that type definition for more
/// information.
///
/// The class allows specifying dependencies on previously calculated contexts
/// + previously generated subelements using 'inputIndices'.
/// The indices in 'inputIndices' refer to the index of the given subelement
/// this instance depends on within 'ASTNode::SubElements'.
/// The special value 'INPUT_DEPENDENCY' represents depending on the
/// input-context of 'ASTNode'.
///
/// Dependencies can additionally be marked 'weak'. In that case, the element
/// and context will be passed to the transfer function if and only if they
/// have been generated previously. Otherwise, an empty optional and nullptr
/// are passed for the AST-node and context of that dependency instead.
///
/// This is the big difference to normal dependencies: They do not force an
/// AST-node to have been generated previously (i.e., do not participate in the
/// topological sort performed by the generator). This makes it legal to have
/// cycles involving weak dependencies.
///
/// It is the user's responsibility to not create cyclic non-weak dependencies.
template <typename TypingContext, typename ASTNode, std::size_t... inputIndices>
class TransferFn {

  template <typename Tuple, std::size_t current, std::size_t... remaining>
  struct CalcCompFn {
    using SubElementType = std::tuple_element_t<
        std::min(unwrapWeak(current),
                 std::tuple_size_v<typename ASTNode::SubElements> - 1),
        typename ASTNode::SubElements>;

    // Recursive case.
    using type = typename CalcCompFn<
        decltype(std::tuple_cat(
            std::declval<Tuple>(),
            std::declval<std::conditional_t<
                current == INPUT_DEPENDENCY,
                // Input case, only add the context.
                std::tuple<const TypingContext &>,
                // Add both the context and the ASTNode to the arguments.
                std::tuple<
                    std::conditional_t<isWeak(current), const TypingContext *,
                                       const TypingContext &>,
                    const std::conditional_t<isWeak(current),
                                             std::optional<SubElementType>,
                                             SubElementType> &>>>())),
        remaining...>::type;
  };

  // Special case required to still allow input dependencies when 'ASTNode'
  // does not have any subelements.
  template <typename Tuple>
  struct CalcCompFn<Tuple, INPUT_DEPENDENCY, 0> {
    // Recursive case.
    using type = typename CalcCompFn<
        decltype(std::tuple_cat(
            std::declval<Tuple>(),
            std::declval<std::tuple<const TypingContext &>>())),
        0>::type;
  };

  // Terminating end-case
  template <class... Args, std::size_t current>
  struct CalcCompFn<std::tuple<Args...>, current> {
    using type = TypingContext(Args...);
  };

  using ContextComputationFn =
      typename CalcCompFn<std::tuple<>, inputIndices..., 0>::type;

public:
  /// Constructs a 'TransferFn' from a function.
  /// The signature of the function is dependent on 'inputIndices'.
  /// Specifically, for every element of 'inputIndices' and in the order as
  /// given in 'inputIndices', the arguments are:
  /// * The input 'TypingContext' if the value is 'INPUT_DEPENDENCY'
  /// * If 'i' is not weak, the output 'TypingContext' of the 'i'th subelement
  /// of 'ASTNode' followed
  ///   by the subelement's AST node itself.
  /// * If 'i' is weak, a pointer to the output 'TypingContext' of the 'i'th
  ///   subelement of 'ASTNode' or null if not present, followed by an optional
  ///   of the subelement's AST node itself if already generated.
  ///
  /// Example:
  /// Dependency<Context, ast::BinaryExpression,
  ///   ast::BINARY_EXPRESSION::RHS, INPUT_DEPENDENCY>(
  ///   [](const Context& rhsContext, const ast::Expression& rhs,
  ///      const Context& inputContext) -> Context {
  ///     ...
  ///   }
  /// )
  /// Dependency<Context, ast::BinaryExpression,
  ///   weak(ast::BINARY_EXPRESSION::RHS), INPUT_DEPENDENCY>(
  ///   [](const Context* rhsContext, const std::optional<ast::Expression>& rhs,
  ///      const Context& inputContext) -> Context {
  ///     ...
  ///   }
  /// )
  ///
  /// The function should always return a 'TypingContext'. All parameters are
  /// passed as const-references.
  explicit TransferFn(std::function<ContextComputationFn> computationFn)
      : computationFn(std::move(computationFn)) {}

  /// Convenience constructor from a constant 'TypingContext' without any
  /// dependencies.
  explicit TransferFn(TypingContext context)
      : TransferFn(
            [context = std::move(context)](auto &&...) { return context; }) {}

  template <typename... Args>
  TypingContext operator()(Args &&...args) const {
    return computationFn(std::forward<Args>(args)...);
  }

  /// Returns an 'OpaqueTransferFn' that runs 'f' in place of this transfer
  /// function, handing it a callable computing this function's result so that
  /// it can adjust what was computed. Exactly 'OpaqueTransferFn::wrap', with
  /// the context type filled in from this class: only the extra dependencies
  /// remain to be spelled out.
  /// TODO: This should ideally return a 'TransferFn' to be able to easily chain
  ///       'wrap's.
  template <std::size_t... extraDependencies, typename F>
  OpaqueTransferFn<ASTNode> wrap(F f) && {
    return OpaqueTransferFn<ASTNode>(std::move(*this))
        .template wrap<TypingContext, extraDependencies...>(std::move(f));
  }

private:
  static_assert(((unwrapWeak(inputIndices) <
                      std::tuple_size_v<typename ASTNode::SubElements> ||
                  inputIndices == INPUT_DEPENDENCY) &&
                 ...),
                "input indices must refer to subelements or the input");

  std::function<ContextComputationFn> computationFn;
};

namespace detail {

template <typename Tuple>
struct NonTerminalsTupleImpl;

template <typename... NonTerminals>
struct NonTerminalsTupleImpl<std::tuple<NonTerminals...>> {
  using type = std::tuple<std::optional<NonTerminals>...>;
};

} // namespace detail

/// Tuple of optionals of all subelements of this ASTNode.
/// This is used to have one consistent API with which to call an
/// 'OpaqueTransferFn' to calculate a context.
/// Elements are optional, since they may not yet have been constructed.
template <typename ASTNode>
using SubElementsTuple =
    typename detail::NonTerminalsTupleImpl<typename ASTNode::SubElements>::type;

/// Tuple of possibly null pointers of all contexts of this ASTNode.
/// This is used to have one consistent API with which to call an
/// 'OpaqueTransferFn' and 'OpaqueOutputTransferFn' to calculate a context.
/// Elements may be null, since they may not yet have been calculated.
template <typename ASTNode>
using ContextTuple =
    std::array<const void *,
               std::tuple_size_v<typename ASTNode::SubElements> + 1>;
/// Same as 'ContextTuple', but the elements are known to be 'TypingContext's.
template <typename ASTNode, typename TypingContext>
using TypedContextTuple =
    std::array<const TypingContext *,
               std::tuple_size_v<typename ASTNode::SubElements> + 1>;

/// Context a 'Projection' handed to 'OpaqueTransferFn::wrap' projects a
/// 'TypingContext' down to, i.e. the one the wrapped transfer function was
/// built for. Deducing it from the projection is what keeps it from having to
/// be spelled out at every call site.
template <typename TypingContext, typename Projection>
using ProjectedContext = std::remove_const_t<
    std::remove_reference_t<decltype(std::declval<const Projection &>()(
        std::declval<const TypingContext &>()))>>;

namespace detail {

/// Returns, as a tuple, the arguments the calling convention of 'TransferFn'
/// passes for the dependency 'index' (see that class): the input context for
/// 'INPUT_DEPENDENCY', and otherwise the subelement's output context followed
/// by its AST node .
///
/// The optionals are unwrapped for a non-weak dependency, which assumes that
/// the required contexts and subelements have already been generated.
template <std::size_t index, typename ASTNode, typename TypingContext>
auto getDependencyArguments(
    const SubElementsTuple<ASTNode> &subElements,
    const TypedContextTuple<ASTNode, TypingContext> &contexts) {
  if constexpr (index == INPUT_DEPENDENCY) {
    return std::forward_as_tuple(*contexts.back());
  } else if constexpr (isWeak(index)) {
    return std::make_tuple(std::get<unwrapWeak(index)>(contexts),
                           std::cref(std::get<unwrapWeak(index)>(subElements)));
  } else {
    return std::forward_as_tuple(*std::get<index>(contexts),
                                 *std::get<index>(subElements));
  }
}

} // namespace detail

/// Opaque-wrapper over 'TransferFn' that can be constructed from any instance
/// of 'TransferFn' with the same 'ASTNode'.
/// Users should construct 'TransferFn' instances instead.
///
/// Mainly used as a return type in 'AbstractTypeSystem' where templates cannot
/// or shouldn't be used.
template <typename ASTNode>
class OpaqueTransferFn {

public:
  /// Constructs an 'OpaqueTransferFn' from a 'Dependency'.
  template <typename TypingContext, std::size_t... inputIndices>
  /*implicit*/ OpaqueTransferFn(
      TransferFn<TypingContext, ASTNode, inputIndices...> dep)
      : OpaqueTransferFn(
            llvm::type_identity<TypingContext>{},
            []() -> llvm::ArrayRef<std::size_t> {
              // Since the number (and values) of input indices are known at
              // compile time we can define and reference a statically allocated
              // array in an 'ArrayRef' without lifetime issues. A unique array
              // is created for every template instantiation.
              constexpr static std::array<std::size_t, sizeof...(inputIndices)>
                  storage{inputIndices...};
              return storage;
            }(),
            [dep = std::move(dep)](
                const SubElementsTuple<ASTNode> &subElements,
                const TypedContextTuple<ASTNode, TypingContext> &contexts)
                -> TypingContext {
              // Construct a tuple of all arguments that 'dep' should be called
              // with.
              auto argTuple = std::tuple_cat(
                  detail::getDependencyArguments<inputIndices, ASTNode>(
                      subElements, contexts)...);

              return std::apply(dep, std::move(argTuple));
            }) {}

  /// Low-level type safe constructor.
  /// This assumes that all contexts passed by the generator are of type
  /// 'TypingContext' and enforces that 'f' returns a 'TypingContext'.
  /// This constructor is low-level as it operates on the raw-calling convention
  /// and allows passing arbitrary indices.
  /// Users are encouraged to use 'TransferFn' whenever possible.
  ///
  /// The first parameter is used to deduce 'TypingContext'.
  /// The callable 'f' is expected to have the signature:
  ///   TypingContext(const SubElementsTuple<ASTNode> &,
  ///                 const TypedContextTuple<ASTNode, TypingContext> &)
  template <typename TypingContext, typename ConcreteTransferFn>
  explicit OpaqueTransferFn(
      llvm::type_identity<TypingContext>,
      std::variant<llvm::ArrayRef<std::size_t>, std::vector<std::size_t>>
          inputIndices,
      ConcreteTransferFn &&f)
      : computationFn([f = std::forward<ConcreteTransferFn>(f)](
                          const SubElementsTuple<ASTNode> &nonTerminals,
                          const ContextTuple<ASTNode> &tuple) -> OpaqueContext {
          TypedContextTuple<ASTNode, TypingContext> unwrapped{};
          for (auto &&[unwrappedEl, wrappedEl] :
               llvm::zip_equal(unwrapped, tuple))
            unwrappedEl = reinterpret_cast<const TypingContext *>(wrappedEl);

          TypingContext result = f(nonTerminals, unwrapped);
          return OpaqueContext(std::move(result));
        }),
        inputIndices(std::move(inputIndices)) {}

  /// Returns the indices of the subelements (or input) that this dependency
  /// depends on.
  llvm::ArrayRef<std::size_t> getInputDependencies() const {
    return std::visit(
        [](auto &&value) -> llvm::ArrayRef<std::size_t> { return value; },
        inputIndices);
  }

  /// Returns an 'OpaqueTransferFn' over 'TypingContext' that runs 'f' in place
  /// of 'this', handing 'this' to it so that it can run it and adjust or
  /// reinterpret what it computed.
  ///
  /// 'f' is called as
  ///
  ///   TypingContext(function_ref<SubContext()> wrapped, const Dependency &...)
  ///
  /// where the dependency arguments are exactly the ones 'TransferFn' passes
  /// for 'extraDependencies'.
  /// 'wrapped' is a callable taking no arguments and returning the context this
  /// transfer function originally computed.
  /// 'TypingContext' is the new context type that the returned wrapper should
  /// accept.
  ///
  /// If 'this' was originally created for a different context type 'SubContext,
  /// 'projection' can be used to map 'TypingContext' to 'SubContext'.
  /// 'SubContext' cannot be specified explicitly but should simply be the type
  /// returned by 'projection'.
  /// It must be callable as 'const SubContext&(const TypingContext&)'.
  ///
  /// 'extraDependencies' are unioned into this transfer function's own, for a
  /// wrapper that needs subelements the wrapped function did not ask for. Like
  /// any dependency they are thereby also forced to be generated first.
  template <typename TypingContext, std::size_t... extraDependencies,
            typename F, typename Projection = llvm::identity>
  OpaqueTransferFn wrap(F f, Projection projection = {}) && {
    using SubContext = ProjectedContext<TypingContext, Projection>;

    llvm::ArrayRef<std::size_t> own = getInputDependencies();
    std::vector indices(own.begin(), own.end());
    constexpr std::array<std::size_t, sizeof...(extraDependencies)> extra{
        extraDependencies...};
    indices.insert(indices.end(), extra.begin(), extra.end());
    // Remove duplicates.
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());

    return OpaqueTransferFn(
        llvm::type_identity<TypingContext>{}, std::move(indices),
        [wrapped = std::move(*this), f = std::move(f),
         projection = std::move(projection)](
            const SubElementsTuple<ASTNode> &subElements,
            const TypedContextTuple<ASTNode, TypingContext> &contexts)
            -> TypingContext {
          auto callWrapped = [&] {
            return wrapped.template call<SubContext>(
                subElements,
                mapTuplesIntoArray(
                    [&](const TypingContext *context) -> const SubContext * {
                      return context ? &projection(*context) : nullptr;
                    },
                    contexts));
          };

          return std::apply(
              f, std::tuple_cat(
                     std::tuple(llvm::function_ref<SubContext()>(callWrapped)),
                     detail::getDependencyArguments<extraDependencies, ASTNode>(
                         subElements, contexts)...));
        });
  }

  /// Calculates the context from the currently calculated subelements and
  /// contexts. Internal API that should only be used by the generator.
  OpaqueContext operator()(const SubElementsTuple<ASTNode> &subElements,
                           const ContextTuple<ASTNode> &contexts) const {
    return computationFn(subElements, contexts);
  }

  /// More type-safe variant of the call operator that accepts and returns
  /// 'TypingContext' instead of 'OpaqueContext'. It is the users responsibility
  /// that 'TypingContext' matches the 'TypingContext' of the 'TransferFn' this
  /// was originally constructed with.
  template <typename TypingContext>
  TypingContext
  call(const SubElementsTuple<ASTNode> &subElements,
       const TypedContextTuple<ASTNode, TypingContext> &contexts) const {
    return (*this)(subElements,
                   mapTuplesIntoArray([](const TypingContext *context)
                                          -> const void * { return context; },
                                      contexts))
        .template cast<TypingContext>();
  }

private:
  std::function<OpaqueContext(const SubElementsTuple<ASTNode> &nonTerminals,
                              const ContextTuple<ASTNode> &tuple)>
      computationFn;
  std::variant<llvm::ArrayRef<std::size_t>, std::vector<std::size_t>>
      inputIndices;
};

/// Class responsible for calculating the output context after generating an
/// 'ASTNode' instance.
/// It primarily differs from 'TransferFn' in that it receives a fully
/// constructed instance of 'ASTNode' rather than subelements and is always
/// executed last.
/// There is no way for a 'TransferFn' to receive the final fully constructed
/// 'ASTNode' necessitating this being a separate class.
///
/// For example, given a 'TransferFn<ArrayAssignmentStatement, ...>' for an
/// array assignment of the form:
///   ARRAY[INDEX] = VALUE
///
/// If it its input dependencies are 'ArrayAssignmentStatement::ARRAY',
/// 'ArrayAssignmentStatement::NAME' and 'INPUT_CONTEXT' (i.e.
/// TransferFn<ArrayAssignmentStatement, ARRAY, NAME, INPUT_CONTEXT> in C++)
/// then its function object has the signature:
///
/// (const TypingContext& arrayContext, const ArrayParameter& arrayParameter,
///  const TypingContext& indexContext, const Expression& index,
///  const TypingContext& inputContext) -> TypingContext
///
/// An 'OutputTransferFn' with the same input context, in contrast, no longer
/// receives the AST subelements but the final generated 'ASTNode' as first
/// parameter. The function object for the above must have the signature:
///
/// (const ArrayAssignmentStatement& node,
///  const TypingContext& arrayContext, const TypingContext& indexContext,
///  const TypingContext& inputContext) -> TypingContext
template <typename TypingContext, typename ASTNode, std::size_t... inputIndices>
class OutputTransferFn {

  using ContextComputationFn = TypingContext(
      const ASTNode &,
      const std::conditional_t<static_cast<bool>(inputIndices), TypingContext,
                               TypingContext> &...);

public:
  /// Constructs a 'OutputTransferFn' from a function object
  /// Like in 'TransferFn', the 'inputDependencies' specify the output contexts
  /// of the corresponding subelements that should be passed into the function
  /// object.
  /// The function object is expected to have the signature:
  ///
  /// TypingContext(const ASTNode& node, const TypingContext&...)
  ///
  /// where the typing contexts after the ast node correspond to the output
  /// contexts of the subelements.
  /// Note that unlike 'TransferFn', no subelement AST nodes are passed.
  /// Instead the fully constructed 'ASTNode' is passed as the first parameter.
  explicit OutputTransferFn(std::function<ContextComputationFn> computationFn)
      : computationFn(std::move(computationFn)) {}

  /// Convenience constructor from a constant 'TypingContext' without any
  /// dependencies.
  explicit OutputTransferFn(TypingContext context)
      : OutputTransferFn(
            [context = std::move(context)](auto &&...) { return context; }) {}

  template <typename... Args>
  TypingContext operator()(Args &&...args) const {
    return computationFn(std::forward<Args>(args)...);
  }

  /// Returns an 'OpaqueOutputTransferFn' that runs 'f' in place of this
  /// output transfer function, handing it a callable computing this
  /// function's result so that it can adjust what was computed. Exactly
  /// 'OpaqueOutputTransferFn::wrap', with the context type filled in from
  /// this class: only the extra dependencies remain to be spelled out.
  /// TODO: This should ideally return a 'OutputTransferFn' to be able to easily
  ///       chain 'wrap's.
  template <std::size_t... extraDependencies, typename F>
  OpaqueOutputTransferFn<ASTNode> wrap(F f) && {
    return OpaqueOutputTransferFn<ASTNode>(std::move(*this))
        .template wrap<TypingContext, extraDependencies...>(std::move(f));
  }

private:
  std::function<ContextComputationFn> computationFn;
};

/// Opaque-wrapper over 'OutputTransferFn' that can be constructed from any
/// instance of 'OutputTransferFn' with the same 'ASTNode'. Users should
/// construct 'OutputTransferFn' instances instead.
///
/// Mainly used as a return type in 'AbstractTypeSystem' where templates cannot
/// or shouldn't be used.
template <typename ASTNode>
class OpaqueOutputTransferFn {
public:
  /// Constructs an 'OpaqueOutputTransferFn' from a 'OutputTransferFn'.
  template <typename TypingContext, std::size_t... inputIndices>
  /*implicit*/ OpaqueOutputTransferFn(
      OutputTransferFn<TypingContext, ASTNode, inputIndices...> &&dep)
      : OpaqueOutputTransferFn(
            llvm::type_identity<TypingContext>{},
            [dep = std::move(dep)](
                const ASTNode &astNode,
                const TypedContextTuple<ASTNode, TypingContext> &contexts)
                -> TypingContext {
              return dep(
                  astNode,
                  *contexts[std::min(inputIndices, contexts.size() - 1)]...);
            }) {}

  /// Low-level type safe constructor.
  /// This assumes that all contexts passed by the generator are of type
  /// 'TypingContext' and enforces that 'f' returns a 'TypingContext'.
  /// This constructor is low-level as it operates on the raw-calling convention
  /// and allows passing arbitrary indices.
  /// Users are encouraged to use 'OutputTransferFn' whenever possible.
  ///
  /// The first parameter is used to deduce 'TypingContext'.
  /// The callable 'f' is expected to have the signature:
  ///   TypingContext(const ASTNode &,
  ///                 const TypedContextTuple<ASTNode, TypingContext> &)
  template <typename TypingContext, typename ConcreteTransferFn>
  OpaqueOutputTransferFn(llvm::type_identity<TypingContext>,
                         ConcreteTransferFn &&f)
      : computationFn(
            [f = std::forward<ConcreteTransferFn>(f)](
                const ASTNode &astNode,
                const ContextTuple<ASTNode> &contexts) -> OpaqueContext {
              TypedContextTuple<ASTNode, TypingContext> unwrapped{};
              for (auto &&[unwrappedEl, wrappedEl] :
                   llvm::zip_equal(unwrapped, contexts)) {
                if (!wrappedEl) {
                  unwrappedEl = nullptr;
                  continue;
                }
                unwrappedEl =
                    reinterpret_cast<const TypingContext *>(wrappedEl);
              }
              TypingContext result = f(astNode, unwrapped);
              return OpaqueContext(std::move(result));
            }) {}

  /// Calculates the context from the new ASTNode and the contexts.
  /// Internal API that should only be used by the generator.
  OpaqueContext operator()(const ASTNode &astNode,
                           const ContextTuple<ASTNode> &contexts) const {
    return computationFn(astNode, contexts);
  }

  /// Returns an 'OpaqueOutputTransferFn' over 'TypingContext' that runs 'f' in
  /// place of 'this', handing 'this' to it so that it can run it and adjust or
  /// reinterpret what it computed.
  ///
  /// 'f' is called as
  ///
  ///   TypingContext(function_ref<SubContext()> wrapped, const ASTNode &,
  ///                 const TypingContext &...)
  ///
  /// which is 'OutputTransferFn's convention with 'wrapped' put in front: the
  /// fully constructed AST node, then one output context per entry of
  /// 'extraDependencies', with 'INPUT_DEPENDENCY' naming the input context.
  ///
  /// If 'this' was originally created for a different context type 'SubContext,
  /// 'projection' can be used to map 'TypingContext' to 'SubContext'.
  /// 'SubContext' cannot be specified explicitly but should simply be the type
  /// returned by 'projection'.
  /// It must be callable as 'const SubContext&(const TypingContext&)'.
  template <typename TypingContext, std::size_t... extraDependencies,
            typename F, typename Projection = llvm::identity>
  OpaqueOutputTransferFn wrap(F f, Projection projection = {}) && {
    using SubContext = ProjectedContext<TypingContext, Projection>;

    return OpaqueOutputTransferFn(
        llvm::type_identity<TypingContext>{},
        [wrapped = std::move(*this), f = std::move(f),
         projection = std::move(projection)](
            const ASTNode &astNode,
            const TypedContextTuple<ASTNode, TypingContext> &contexts)
            -> TypingContext {
          auto callWrapped = [&] {
            return wrapped.template call<SubContext>(
                astNode,
                mapTuplesIntoArray(
                    [&](const TypingContext *context) -> const SubContext * {
                      return context ? &projection(*context) : nullptr;
                    },
                    contexts));
          };

          // Like 'OutputTransferFn', an output transfer function is handed
          // output contexts only, 'INPUT_DEPENDENCY' clamping to the input one.
          return f(
              llvm::function_ref<SubContext()>(callWrapped), astNode,
              *contexts[std::min(extraDependencies, contexts.size() - 1)]...);
        });
  }

  /// More type-safe variant of the call operator that accepts and returns
  /// 'TypingContext' instead of 'OpaqueContext'. It is the users responsibility
  /// that 'TypingContext' matches the 'TypingContext' of the 'TransferFn' this
  /// was originally constructed with.
  template <typename TypingContext>
  TypingContext
  call(const ASTNode &astNode,
       const TypedContextTuple<ASTNode, TypingContext> &contexts) const {
    return (*this)(astNode,
                   mapTuplesIntoArray([](const TypingContext *context)
                                          -> const void * { return context; },
                                      contexts))
        .template cast<TypingContext>();
  }

private:
  std::function<OpaqueContext(const ASTNode &astNode,
                              const ContextTuple<ASTNode> &contexts)>
      computationFn;
};

namespace details {
template <typename ASTNode, typename Tuple = typename ASTNode::SubElements>
struct CalculateDependencyArray;

template <typename ASTNode, typename... SubElements>
struct CalculateDependencyArray<ASTNode, std::tuple<SubElements...>> {
  using type = std::tuple<
      std::conditional_t<true, OpaqueTransferFn<ASTNode>, SubElements>...,
      OpaqueOutputTransferFn<ASTNode>>;
};
} // namespace details

/// Tuple of transfer functions returned by 'AbstractTypeSystem' for every
/// 'ASTNode'.
/// The tuple contains as many elements as there are subelements in 'ASTNode'
/// plus one.
/// The corresponding index in the tuple corresponds to the 'OpaqueTransferFn'
/// instance used to calculate the input context for that subelement.
/// The special last element in the tuple is a 'OutputTransferFn' that
/// calculates the output context for the 'ASTNode'.
template <typename ASTNode>
using TransferFnArray =
    typename details::CalculateDependencyArray<ASTNode>::type;

namespace detail {

/// Deduces the 'ASTNode' of a 'TransferFnArray' from its output transfer
/// function. Only used in unevaluated contexts.
template <typename ASTNode>
ASTNode transferFnArrayASTNode(const OpaqueOutputTransferFn<ASTNode> &) {
  llvm_unreachable("template mechanism only");
}

} // namespace detail

/// 'ASTNode' of the 'TransferFnArray' instantiation 'TransferFns'.
/// Since 'TransferFnArray' is an alias template, 'ASTNode' cannot be deduced
/// from function parameters of that type. Functions wishing to deduce it should
/// accept the tuple as a generic type parameter and use this alias instead.
template <typename TransferFns>
using TransferFnArrayASTNode = decltype(detail::transferFnArrayASTNode(
    std::get<std::tuple_size_v<TransferFns> - 1>(
        std::declval<const TransferFns &>())));

/// Abstract base class for all type systems. Users of a type system such as
/// the C generator use this interface in conjunction with 'OpaqueContext' to be
/// able to pass on contexts for generating AST elements without needing to know
/// about the concrete context type used by the type system.
///
/// Without this abstract interface, generators would need to be almost entirely
/// C++ templates instantiated with a type system instance.
///
/// While it is possible for a type system to directly inherit from
/// 'AbstractTypeSystem', implementing the various 'check*' methods would
/// require manual boxing and unboxing of 'OpaqueContext's to the
/// type system's 'TypingContext'.
///
/// The 'TypeSystem' base class below should be used instead to automate this by
/// overriding all the methods in  'AbstractTypeSystem' that box and unbox
/// 'OpaqueContext's and dispatch to corresponding (non-opaque) methods
/// in the derived class.
/// It also offers common and convenient default implementations of 'check*'
/// and 'discard*' methods.
class AbstractTypeSystem {
public:
  virtual ~AbstractTypeSystem();

  virtual TransferFnArray<ast::Function> getFunctionTransferFns() = 0;

  virtual TransferFnArray<ast::ReturnStatement>
  getReturnStatementTransferFns() = 0;

  virtual bool discardScalarTypeOpaque(const ast::ScalarType &scalarType,
                                       const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ScalarType> getScalarTypeTransferFns() = 0;

  virtual bool discardReturnTypeOpaque(const ast::ReturnType &,
                                       const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ReturnType> getReturnTypeTransferFns() = 0;

  /// Returns true if the generator should discard this binary expression
  /// based on the given input context.
  virtual bool discardBinaryExpressionOpaque(ast::BinaryExpression::Op op,
                                             const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::BinaryExpression>
  getBinaryExpressionTransferFns(ast::BinaryExpression::Op op) = 0;

  virtual bool discardUnaryExpressionOpaque(ast::UnaryExpression::Op op,
                                            const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::UnaryExpression>
  getUnaryExpressionTransferFns(ast::UnaryExpression::Op op) = 0;

  virtual bool discardVariableOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::Variable> getVariableTransferFns() = 0;

  virtual bool discardCastExpressionOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::CastExpression>
  getCastExpressionTransferFns() = 0;

  virtual bool
  discardConditionalExpressionOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ConditionalExpression>
  getConditionalExpressionTransferFns() = 0;

  virtual std::optional<ast::Constant>
  discardConstantOpaque(const ast::Constant &,
                        const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::Constant> getConstantTransferFns() = 0;

  virtual bool
  discardExistingScalarParameterOpaque(const ast::ScalarParameter &,
                                       const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ExistingScalarParameter>
  getExistingScalarParameterTransferFns() = 0;

  virtual bool
  discardFreshScalarParameterOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ScalarParameter>
  getFreshScalarParameterTransferFns() = 0;

  virtual bool
  discardArrayReadExpressionOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ArrayReadExpression>
  getArrayReadExpressionTransferFns() = 0;

  virtual bool
  discardExistingArrayParameterOpaque(const ast::ArrayParameter &,
                                      const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ExistingArrayParameter>
  getExistingArrayParameterTransferFns() = 0;

  virtual bool
  discardFreshArrayParameterOpaque(const OpaqueContext &context) = 0;

  virtual std::optional<std::size_t>
  discardArrayDimensionOpaque(std::size_t dimension,
                              const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ArrayParameter>
  getFreshArrayParameterTransferFns() = 0;

  virtual bool
  discardArrayAssignmentStatementOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ArrayAssignmentStatement>
  getArrayAssignmentStatementTransferFns() = 0;

  virtual bool
  discardScalarAssignmentStatementOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ScalarAssignmentStatement>
  getScalarAssignmentStatementTransferFns() = 0;

  virtual bool discardStatementListOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::StatementList> getStatementListTransferFns() = 0;

  virtual bool
  discardStructuredForStatementOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::StructuredForStatement>
  getStructuredForStatementTransferFns() = 0;

  virtual bool discardIfElseStatementOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::IfElseStatement>
  getIfElseStatementTransferFns() = 0;

  virtual bool discardLocalVariableDeclarationStatementOpaque(
      const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::LocalVariableDeclarationStatement>
  getLocalVariableDeclarationStatementTransferFns() = 0;

  virtual bool discardBreakStatementOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::BreakStatement>
  getBreakStatementTransferFns() = 0;

  virtual bool discardContinueStatementOpaque(const OpaqueContext &context) = 0;

  virtual TransferFnArray<ast::ContinueStatement>
  getContinueStatementTransferFns() = 0;

  using ExpressionKey =
      std::variant<ast::Constant::Tag, ast::CastExpression::Tag,
                   ast::Variable::Tag, ast::ArrayReadExpression::Tag,
                   ast::ConditionalExpression::Tag, ast::BinaryExpression::Tag,
                   ast::UnaryExpression::Tag>;

  /// Returns the probability table for a given expression, represented by their
  /// tag, to be selected.
  ///
  /// The method may return different probabilities for different contexts but
  /// should be a pure function otherwise.
  virtual ProbabilityTable<ExpressionKey>
  getExpressionProbabilityTableOpaque(const OpaqueContext &context) = 0;

  using StatementKey =
      std::variant<ast::StructuredForStatement::Tag, ast::IfElseStatement::Tag,
                   ast::LocalVariableDeclarationStatement::Tag,
                   ast::BreakStatement::Tag, ast::ContinueStatement::Tag,
                   ast::ArrayAssignmentStatement::Tag,
                   ast::ScalarAssignmentStatement::Tag>;

  /// Returns the probability table for a given statement, represented by their
  /// tag, to be selected.
  ///
  /// The method may return different probabilities for different contexts but
  /// should be a pure function otherwise.
  virtual ProbabilityTable<StatementKey>
  getStatementProbabilityTableOpaque(const OpaqueContext &context) = 0;
};

/// CRTP-Base class for all implementations of a type system.
/// See https://en.cppreference.com/w/cpp/language/crtp.html for an explanation
/// of CRTP.
/// The 'Self' template type parameter should be the class deriving from
/// 'TypeSystem'.
///
/// Type systems are used to "guide" the generator by 1) deriving new contexts
/// used when generating sub-elements of an AST-node or 2) rejecting AST-nodes
/// entirely based on the current type context.
///
/// All type checking is performed under a given context specified as the
/// 'TypingContext' template parameter. Every AST node is initially generated
/// using an input context passed into the 'discard*' method of the AST node
/// which may discard the AST node. Otherwise, new contexts for the subelements
/// of the AST node can be derived.
///
/// The transfer functions allow specifying how input contexts for AST
/// elements should be calculated.
/// Specifically, an instance of 'TransferFn' can specify that it depends on the
/// context and AST node of a sibling subelement in addition to, or instead of
/// the input context.
/// Example:
/// Given the C expression 'a[i]', an input context can be derived for
/// generating 'i' using knowledge gained from the output context and AST node
/// 'a'.
/// The generator uses this knowledge to generate the AST node of 'a' before
/// 'i'.
///
/// Note: We call it contexts rather than constraints to match literature, and
/// as it more generally informs an AST-node generation about the type-system
/// state rather than necessarily putting requirements on an AST-node
/// generation.
///
/// The logic that should be implemented can be thought of as inversions of the
/// usual type checking rules seen in literature.
/// E.g. assuming a type system where the context is a two-state variable that
/// requires the expression to either be an integer type or a floating point
/// type, then a typing rule for conditional expressions might look as follows:
///
/// {integer} |- cond   {A} |- lhs   {A} |- rhs
/// -------------------------------------------
///        {A} |- cond ? lhs : rhs
///
/// which can also be written as:
/// ({integer} |- cond) -> ({A} |- lhs) -> ({A} |- rhs) -> ({A} |- cond ? lhs :
/// rhs)
///
/// The corresponding 'getConditionalExpressionTransferFns' method
/// instead implements:
/// ({A} |- cond ? lhs : rhs) -> ({integer} |- cond) -> ({A} |- lhs) -> ({A} |-
/// rhs) where 'A' is the input context and the three clauses correspond to the
/// input contexts of the sub elements.
///
/// The current implementation how a type system is used in the base generator
/// has a few constraints:
/// * For any given context, it must always be possible to generate some
///   expression, otherwise the generator loops forever.
/// * For any given context, it must always be possible to generate a function
///   return type.
template <typename TypingContext, typename Self>
class TypeSystem : public AbstractTypeSystem {
protected:
  /// Returns an instance of 'TransferFn' which simply forwards the context
  /// from the input to the subelement.
  template <typename ASTNode>
  static auto copyFromInput() {
    return copyFrom<ASTNode, INPUT_DEPENDENCY>();
  }

  /// Returns an instance of 'TransferFn' which forwards the context
  /// from the given index to the subelement.
  template <typename ASTNode, std::size_t index>
  static auto copyFrom() {
    return TransferFn<ASTNode, index>(
        [](const TypingContext &context, auto &&...) { return context; });
  }

  /// Returns an instance of 'TransferFn' which forwards the first present
  /// context from the possibly-weak dependencies in 'indices'.
  /// At least one dependency must not be weak.
  template <typename ASTNode, std::size_t... indices>
  static auto copyFirstOf() {
    static_assert((!isWeak(indices) || ...),
                  "at least one of 'indices' must not be weak");

    return TransferFn<ASTNode, indices...>([](auto &&...args) {
      std::optional<TypingContext> result;
      foreachInTuples(
          [&](auto &&element) {
            if (result)
              return;

            if constexpr (std::is_same_v<std::decay_t<decltype(element)>,
                                         TypingContext>) {
              result = element;
            }
            if constexpr (std::is_same_v<std::decay_t<decltype(element)>,
                                         const TypingContext *>) {
              if (element)
                result = *element;
            }
          },
          std::forward_as_tuple(std::forward<decltype(args)>(args)...));

      return std::move(*result);
    });
  }

  /// Returns a noop 'OutputTransferFn' that keeps the output context
  /// equal to the input context.
  template <typename ASTNode>
  static auto copyInputToOutput() {
    return copyToOutput<ASTNode, INPUT_DEPENDENCY>();
  }

  /// Returns a 'OutputTransferFn' whose output context will be equivalent to
  /// the output context of 'index' subelement.
  template <typename ASTNode, std::size_t index>
  static auto copyToOutput() {
    return OutputTransferFn<ASTNode, index>(
        [](const auto &, const TypingContext &context) { return context; });
  }

public:
  template <typename ASTNode, std::size_t... inputIndices>
  using TransferFn = TransferFn<TypingContext, ASTNode, inputIndices...>;

  template <typename ASTNode, std::size_t... inputIndices>
  using OutputTransferFn =
      OutputTransferFn<TypingContext, ASTNode, inputIndices...>;

  /// Shorthand for derived classes to be able to call the default
  /// implementation of methods.
  using Super = TypeSystem;
  using Context = TypingContext;

  /// Returns the transfer function used for every subelement of 'ASTNode' by
  /// default.
  /// A derived class may override it to globally change the default.
  ///
  /// This implementation simply forwards the input context to the subelement.
  template <typename ASTNode>
  static auto defaultTransferFn() {
    return copyFromInput<ASTNode>();
  }

  /// Output-context counterpart of 'defaultTransferFn'.
  ///
  /// This implementation copies the input context to the output.
  template <typename ASTNode>
  static auto defaultOutputTransferFn() {
    return copyInputToOutput<ASTNode>();
  }

private:
  /// Shorthands dispatching to the most derived class' 'defaultTransferFn'
  /// and 'defaultOutputTransferFn'; they keep the default 'get*TransferFns'
  /// implementations below readable.
  template <typename ASTNode>
  auto defaultFn() {
    return self().template defaultTransferFn<ASTNode>();
  }

  template <typename ASTNode>
  auto defaultOutputFn() {
    return self().template defaultOutputTransferFn<ASTNode>();
  }

public:
  // Methods that can be overwritten in subclasses. Note these are not virtual
  // since we use CRTP-techniques to call these. They may be but are not
  // required to be static.

  TransferFnArray<ast::Function> getFunctionTransferFns() override {
    return {
        /*return type=*/defaultFn<ast::Function>(),
        /*statement list=*/defaultFn<ast::Function>(),
        /*return statement=*/defaultFn<ast::Function>(),
        /*output=*/defaultOutputFn<ast::Function>(),
    };
  }

  TransferFnArray<ast::ReturnStatement>
  getReturnStatementTransferFns() override {
    return {
        /*return value=*/defaultFn<ast::ReturnStatement>(),
        /*output=*/defaultOutputFn<ast::ReturnStatement>(),
    };
  }

  static bool discardScalarType(const ast::ScalarType &,
                                const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::ScalarType> getScalarTypeTransferFns() override {
    return /*output=*/defaultOutputFn<ast::ScalarType>();
  }

  bool discardReturnType(const ast::ReturnType &returnType,
                         const TypingContext &context) {
    // Default implementation dispatches to 'checkScalarType'.
    return llvm::TypeSwitch<ast::ReturnType, bool>(returnType)
        .Case([](const ast::VoidType *) { return false; })
        .Case([&](const ast::ScalarType *scalar) {
          return self().discardScalarType(*scalar, context);
        });
  }

  TransferFnArray<ast::ReturnType> getReturnTypeTransferFns() override {
    return /*output=*/defaultOutputFn<ast::ReturnType>();
  }

  static bool discardBinaryExpression(ast::BinaryExpression::Op,
                                      const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::BinaryExpression>
  getBinaryExpressionTransferFns(ast::BinaryExpression::Op op) override {
    // Default implementation: Simply propagates the context to the subelements.
    return {/*lhs=*/defaultFn<ast::BinaryExpression>(),
            /*rhs=*/defaultFn<ast::BinaryExpression>(),
            /*output=*/defaultOutputFn<ast::BinaryExpression>()};
  }

  static bool discardUnaryExpression(ast::UnaryExpression::Op,
                                     const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::UnaryExpression>
  getUnaryExpressionTransferFns(ast::UnaryExpression::Op op) override {
    return {
        /*operand=*/defaultFn<ast::UnaryExpression>(),
        /*output=*/defaultOutputFn<ast::UnaryExpression>(),
    };
  }

  static bool discardVariable(const TypingContext &) { return false; }

  TransferFnArray<ast::Variable> getVariableTransferFns() override {
    return {
        /*parameter=*/defaultFn<ast::Variable>(),
        /*output=*/defaultOutputFn<ast::Variable>(),
    };
  }

  static bool discardCastExpression(const TypingContext &) { return false; }

  TransferFnArray<ast::CastExpression> getCastExpressionTransferFns() override {
    return {
        /*target type=*/defaultFn<ast::CastExpression>(),
        /*operand=*/defaultFn<ast::CastExpression>(),
        /*output=*/defaultOutputFn<ast::CastExpression>(),
    };
  }

  static bool discardConditionalExpression(const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::ConditionalExpression>
  getConditionalExpressionTransferFns() override {
    // Default implementation: Simply propagates the context to the
    // subelements.
    return {
        /*condition=*/defaultFn<ast::ConditionalExpression>(),
        /*true value=*/defaultFn<ast::ConditionalExpression>(),
        /*false value=*/defaultFn<ast::ConditionalExpression>(),
        /*output=*/defaultOutputFn<ast::ConditionalExpression>(),
    };
  }

  std::optional<ast::Constant> discardConstant(const ast::Constant &constant,
                                               const TypingContext &context) {
    if (self().discardScalarType(constant.getType(), context))
      return std::nullopt;

    return constant;
  }

  TransferFnArray<ast::Constant> getConstantTransferFns() override {
    return /*output=*/defaultOutputFn<ast::Constant>();
  }

  bool discardExistingScalarParameter(const ast::ScalarParameter &parameter,
                                      const TypingContext &context) {
    return self().discardScalarType(parameter.getDataType(), context);
  }

  TransferFnArray<ast::ExistingScalarParameter>
  getExistingScalarParameterTransferFns() override {
    return {
        /*output=*/defaultOutputFn<ast::ExistingScalarParameter>(),
    };
  }

  static bool discardFreshScalarParameter(const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::ScalarParameter>
  getFreshScalarParameterTransferFns() override {
    return {
        /*data type=*/defaultFn<ast::ScalarParameter>(),
        /*output=*/defaultOutputFn<ast::ScalarParameter>(),
    };
  }

  static bool discardArrayReadExpression(const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::ArrayReadExpression>
  getArrayReadExpressionTransferFns() override {
    return {/*array parameter=*/defaultFn<ast::ArrayReadExpression>(),
            /*index=*/defaultFn<ast::ArrayReadExpression>(),
            /*output=*/defaultOutputFn<ast::ArrayReadExpression>()};
  }

  bool discardExistingArrayParameter(const ast::ArrayParameter &parameter,
                                     const TypingContext &context) {
    return self().discardScalarType(parameter.getElementType(), context);
  }

  TransferFnArray<ast::ExistingArrayParameter>
  getExistingArrayParameterTransferFns() override {
    return {
        /*output=*/defaultOutputFn<ast::ExistingArrayParameter>(),
    };
  }

  static bool discardFreshArrayParameter(const TypingContext &) {
    return false;
  }

  static std::optional<std::size_t>
  discardArrayDimension(std::size_t dimension, const TypingContext &) {
    return dimension;
  }

  TransferFnArray<ast::ArrayParameter>
  getFreshArrayParameterTransferFns() override {
    return {
        /*element type=*/defaultFn<ast::ArrayParameter>(),
        /*dimension=*/defaultFn<ast::ArrayParameter>(),
        /*output=*/defaultOutputFn<ast::ArrayParameter>(),
    };
  }

  static bool discardArrayAssignmentStatement(const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::ArrayAssignmentStatement>
  getArrayAssignmentStatementTransferFns() override {
    return TransferFnArray<ast::ArrayAssignmentStatement>{
        /*array parameter=*/defaultFn<ast::ArrayAssignmentStatement>(),
        /*index=*/defaultFn<ast::ArrayAssignmentStatement>(),
        /*value=*/defaultFn<ast::ArrayAssignmentStatement>(),
        /*output=*/defaultOutputFn<ast::ArrayAssignmentStatement>(),
    };
  }

  static bool discardScalarAssignmentStatement(const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::ScalarAssignmentStatement>
  getScalarAssignmentStatementTransferFns() override {
    return TransferFnArray<ast::ScalarAssignmentStatement>{
        /*target=*/defaultFn<ast::ScalarAssignmentStatement>(),
        /*value=*/defaultFn<ast::ScalarAssignmentStatement>(),
        /*output=*/defaultOutputFn<ast::ScalarAssignmentStatement>(),
    };
  }

  static bool discardStatementList(const TypingContext &) { return false; }

  TransferFnArray<ast::StatementList> getStatementListTransferFns() override {
    return TransferFnArray<ast::StatementList>{
        /*statement=*/defaultFn<ast::StatementList>(),
        /*statement list=*/defaultFn<ast::StatementList>(),
        /*output=*/defaultOutputFn<ast::StatementList>(),
    };
  }

  static bool discardStructuredForStatement(const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::StructuredForStatement>
  getStructuredForStatementTransferFns() override {
    return {
        /*iteration variable=*/defaultFn<ast::StructuredForStatement>(),
        /*start=*/defaultFn<ast::StructuredForStatement>(),
        /*end=*/defaultFn<ast::StructuredForStatement>(),
        /*step=*/defaultFn<ast::StructuredForStatement>(),
        /*statements=*/defaultFn<ast::StructuredForStatement>(),
        /*output=*/defaultOutputFn<ast::StructuredForStatement>(),
    };
  }

  static bool discardIfElseStatement(const TypingContext &) { return false; }

  TransferFnArray<ast::IfElseStatement>
  getIfElseStatementTransferFns() override {
    return {
        /*condition=*/copyFromInput<ast::IfElseStatement>(),
        /*if clause=*/copyFromInput<ast::IfElseStatement>(),
        /*else clause=*/copyFromInput<ast::IfElseStatement>(),
        /*output=*/copyInputToOutput<ast::IfElseStatement>(),
    };
  }

  static bool discardLocalVariableDeclarationStatement(const TypingContext &) {
    return false;
  }

  TransferFnArray<ast::LocalVariableDeclarationStatement>
  getLocalVariableDeclarationStatementTransferFns() override {
    return {
        /*data type=*/copyFromInput<ast::LocalVariableDeclarationStatement>(),
        /*local variable=*/
        copyFromInput<ast::LocalVariableDeclarationStatement>(),
        /*initializer=*/copyFromInput<ast::LocalVariableDeclarationStatement>(),
        /*output=*/copyInputToOutput<ast::LocalVariableDeclarationStatement>(),
    };
  }

  static bool discardBreakStatement(const TypingContext &) { return false; }

  TransferFnArray<ast::BreakStatement> getBreakStatementTransferFns() override {
    return /*output=*/defaultOutputFn<ast::BreakStatement>();
  }

  static bool discardContinueStatement(const TypingContext &) { return false; }

  TransferFnArray<ast::ContinueStatement>
  getContinueStatementTransferFns() override {
    return /*output=*/defaultOutputFn<ast::ContinueStatement>();
  }

  static ProbabilityTable<ExpressionKey>
  getExpressionProbabilityTable(const TypingContext &) {
    return {};
  }

  static ProbabilityTable<StatementKey>
  getStatementProbabilityTable(const TypingContext &) {
    return {};
  }

  // Implementations of the virtual methods in 'AbstractTypeSystem'.
  // These are automatically implemented to unbox the 'TypingContext's out of
  // the opaque contexts, calling the corresponding non-opaque 'check*' method
  // and boxing the result into an opaque context again.

  bool discardBinaryExpressionOpaque(ast::BinaryExpression::Op op,
                                     const OpaqueContext &context) final {
    return self().discardBinaryExpression(op, context.cast<TypingContext>());
  }

  bool discardUnaryExpressionOpaque(ast::UnaryExpression::Op op,
                                    const OpaqueContext &context) final {
    return self().discardUnaryExpression(op, context.cast<TypingContext>());
  }

  bool discardVariableOpaque(const OpaqueContext &context) final {
    return self().discardVariable(context.cast<TypingContext>());
  }

  bool discardCastExpressionOpaque(const OpaqueContext &context) final {
    return self().discardCastExpression(context.cast<TypingContext>());
  }

  bool discardConditionalExpressionOpaque(const OpaqueContext &context) final {
    return self().discardConditionalExpression(context.cast<TypingContext>());
  }

  bool discardScalarTypeOpaque(const ast::ScalarType &node,
                               const OpaqueContext &context) final {
    return self().discardScalarType(node, context.cast<TypingContext>());
  }

  bool discardReturnTypeOpaque(const ast::ReturnType &node,
                               const OpaqueContext &context) final {
    return self().discardReturnType(node, context.cast<TypingContext>());
  }

  std::optional<ast::Constant>
  discardConstantOpaque(const ast::Constant &node,
                        const OpaqueContext &context) final {
    return self().discardConstant(node, context.cast<TypingContext>());
  }

  bool
  discardExistingScalarParameterOpaque(const ast::ScalarParameter &node,
                                       const OpaqueContext &context) final {
    return self().discardExistingScalarParameter(node,
                                                 context.cast<TypingContext>());
  }

  bool discardFreshScalarParameterOpaque(const OpaqueContext &context) final {
    return self().discardFreshScalarParameter(context.cast<TypingContext>());
  }

  bool discardArrayReadExpressionOpaque(const OpaqueContext &context) final {
    return self().discardArrayReadExpression(context.cast<TypingContext>());
  }

  bool discardExistingArrayParameterOpaque(const ast::ArrayParameter &node,
                                           const OpaqueContext &context) final {
    return self().discardExistingArrayParameter(node,
                                                context.cast<TypingContext>());
  }

  bool discardFreshArrayParameterOpaque(const OpaqueContext &context) final {
    return self().discardFreshArrayParameter(context.cast<TypingContext>());
  }

  std::optional<std::size_t>
  discardArrayDimensionOpaque(std::size_t dimension,
                              const OpaqueContext &context) final {
    return self().discardArrayDimension(dimension,
                                        context.cast<TypingContext>());
  }

  bool
  discardArrayAssignmentStatementOpaque(const OpaqueContext &context) final {
    return self().discardArrayAssignmentStatement(
        context.cast<TypingContext>());
  }

  bool
  discardScalarAssignmentStatementOpaque(const OpaqueContext &context) final {
    return self().discardScalarAssignmentStatement(
        context.cast<TypingContext>());
  }

  bool discardStatementListOpaque(const OpaqueContext &context) final {
    return self().discardStatementList(context.cast<TypingContext>());
  }

  bool discardStructuredForStatementOpaque(const OpaqueContext &context) final {
    return self().discardStructuredForStatement(context.cast<TypingContext>());
  }

  bool discardIfElseStatementOpaque(const OpaqueContext &context) final {
    return self().discardIfElseStatement(context.cast<TypingContext>());
  }

  bool discardLocalVariableDeclarationStatementOpaque(
      const OpaqueContext &context) final {
    return self().discardLocalVariableDeclarationStatement(
        context.cast<TypingContext>());
  }

  bool discardBreakStatementOpaque(const OpaqueContext &context) final {
    return self().discardBreakStatement(context.cast<TypingContext>());
  }

  bool discardContinueStatementOpaque(const OpaqueContext &context) final {
    return self().discardContinueStatement(context.cast<TypingContext>());
  }

  ProbabilityTable<ExpressionKey>
  getExpressionProbabilityTableOpaque(const OpaqueContext &context) final {
    return self().getExpressionProbabilityTable(context.cast<TypingContext>());
  }

  ProbabilityTable<StatementKey>
  getStatementProbabilityTableOpaque(const OpaqueContext &context) final {
    return self().getStatementProbabilityTable(context.cast<TypingContext>());
  }

  // Generic adaptors.
  //
  // Everything above this point is named after the AST node it is about, which
  // is what makes a type system readable but also what keeps code that is
  // generic over the AST node from being written at all.
  // The methods below turn an 'ASTNode' back into a call of the method
  // corresponding to it, so that such code only has to name the AST node.
  //
  // The methods are called qualified on 'Target', which defaults to the most
  // derived type system and therefore to the very method the caller would have
  // named by hand. One can use a base class as 'Target' type instead to call a
  // super class's implementation.
  //
  // 'TemplateTypeSystem' is the mirror image, implementing all of the methods
  // above from one method template each.

  /// Returns the transfer functions of 'ASTNode' by dispatching to the
  /// 'get*TransferFns' method corresponding to it. 'args' are the extra
  /// arguments that method takes, if any.
  ///
  /// Note that the AST node alone identifies the method.
  template <typename ASTNode, typename Target = Self, typename... Args>
  TransferFnArray<ASTNode> getTransferFn(Args &&...args) {
    Target &target = static_cast<Target &>(*this);
    if constexpr (std::is_same_v<ASTNode, ast::Function>)
      return target.Target::getFunctionTransferFns(std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ReturnStatement>)
      return target.Target::getReturnStatementTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ScalarType>)
      return target.Target::getScalarTypeTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ReturnType>)
      return target.Target::getReturnTypeTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::BinaryExpression>)
      return target.Target::getBinaryExpressionTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::UnaryExpression>)
      return target.Target::getUnaryExpressionTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::Variable>)
      return target.Target::getVariableTransferFns(std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::CastExpression>)
      return target.Target::getCastExpressionTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ConditionalExpression>)
      return target.Target::getConditionalExpressionTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::Constant>)
      return target.Target::getConstantTransferFns(std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ExistingScalarParameter>)
      return target.Target::getExistingScalarParameterTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ScalarParameter>)
      return target.Target::getFreshScalarParameterTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ArrayReadExpression>)
      return target.Target::getArrayReadExpressionTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ExistingArrayParameter>)
      return target.Target::getExistingArrayParameterTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ArrayParameter>)
      return target.Target::getFreshArrayParameterTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ArrayAssignmentStatement>)
      return target.Target::getArrayAssignmentStatementTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ScalarAssignmentStatement>)
      return target.Target::getScalarAssignmentStatementTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::StatementList>)
      return target.Target::getStatementListTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::StructuredForStatement>)
      return target.Target::getStructuredForStatementTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::IfElseStatement>)
      return target.Target::getIfElseStatementTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode,
                                      ast::LocalVariableDeclarationStatement>)
      return target.Target::getLocalVariableDeclarationStatementTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::BreakStatement>)
      return target.Target::getBreakStatementTransferFns(
          std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ContinueStatement>)
      return target.Target::getContinueStatementTransferFns(
          std::forward<Args>(args)...);
    else {
      static_assert(sizeof(ASTNode) == 0,
                    "'ASTNode' does not have any transfer functions");
      llvm_unreachable("does not compile");
    }
  }

  /// Returns whether the terminal 'node' should be discarded in 'context', by
  /// dispatching to the 'discard*' method corresponding to it.
  ///
  /// A terminal is an AST node the generator already has in hand and merely
  /// asks the type system to accept, as opposed to a non-terminal which it is
  /// about to generate from scratch (see 'discardNonTerminal').
  ///
  /// Note that 'discardConstant' and 'discardArrayDimension' are the methods
  /// that may also *replace* the node they are given, which this adaptor cannot
  /// express and therefore reduces to whether it was discarded. Callers that
  /// care have to use the method.
  template <typename ASTNode, typename Target = Self>
  bool discardTerminal(const ASTNode &node, const TypingContext &context) {
    Target &target = static_cast<Target &>(*this);
    if constexpr (std::is_same_v<ASTNode, ast::ScalarType>)
      return target.Target::discardScalarType(node, context);
    else if constexpr (std::is_same_v<ASTNode, ast::ReturnType>)
      return target.Target::discardReturnType(node, context);
    else if constexpr (std::is_same_v<ASTNode, ast::Constant>)
      return !target.Target::discardConstant(node, context);
    else if constexpr (std::is_same_v<ASTNode, std::size_t>)
      // The dimension of an 'ast::ArrayParameter'.
      return !target.Target::discardArrayDimension(node, context);
    else if constexpr (std::is_same_v<ASTNode, ast::ScalarParameter>)
      return target.Target::discardExistingScalarParameter(node, context);
    else if constexpr (std::is_same_v<ASTNode, ast::ArrayParameter>)
      return target.Target::discardExistingArrayParameter(node, context);
    else {
      static_assert(sizeof(ASTNode) == 0,
                    "'ASTNode' is not a terminal that can be discarded");
      llvm_unreachable("does not compile");
    }
  }

  /// Returns whether the generator should refrain from generating 'ASTNode' in
  /// 'context', by dispatching to the 'discard*' method corresponding to it.
  /// 'args' are the extra arguments that method takes, if any -- the operator
  /// of a binary or unary expression being the only ones today.
  ///
  /// A non-terminal is an AST node the generator is about to generate from
  /// scratch, which is every AST node with subelements. Note in particular that
  /// 'ast::ScalarParameter' and 'ast::ArrayParameter' refer to a *fresh*
  /// parameter here, an existing one being a terminal instead (see
  /// 'discardTerminal').
  template <typename ASTNode, typename Target = Self, typename... Args>
  bool discardNonTerminal(const TypingContext &context, Args &&...args) {
    Target &target = static_cast<Target &>(*this);
    if constexpr (std::is_same_v<ASTNode, ast::BinaryExpression>)
      return target.Target::discardBinaryExpression(std::forward<Args>(args)...,
                                                    context);
    else if constexpr (std::is_same_v<ASTNode, ast::UnaryExpression>)
      return target.Target::discardUnaryExpression(std::forward<Args>(args)...,
                                                   context);
    else if constexpr (std::is_same_v<ASTNode, ast::Variable>)
      return target.Target::discardVariable(context,
                                            std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::CastExpression>)
      return target.Target::discardCastExpression(context,
                                                  std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ConditionalExpression>)
      return target.Target::discardConditionalExpression(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ScalarParameter>)
      return target.Target::discardFreshScalarParameter(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ArrayReadExpression>)
      return target.Target::discardArrayReadExpression(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ArrayParameter>)
      return target.Target::discardFreshArrayParameter(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ArrayAssignmentStatement>)
      return target.Target::discardArrayAssignmentStatement(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ScalarAssignmentStatement>)
      return target.Target::discardScalarAssignmentStatement(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::StatementList>)
      return target.Target::discardStatementList(context,
                                                 std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::StructuredForStatement>)
      return target.Target::discardStructuredForStatement(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::IfElseStatement>)
      return target.Target::discardIfElseStatement(context,
                                                   std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode,
                                      ast::LocalVariableDeclarationStatement>)
      return target.Target::discardLocalVariableDeclarationStatement(
          context, std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::BreakStatement>)
      return target.Target::discardBreakStatement(context,
                                                  std::forward<Args>(args)...);
    else if constexpr (std::is_same_v<ASTNode, ast::ContinueStatement>)
      return target.Target::discardContinueStatement(
          context, std::forward<Args>(args)...);
    else {
      static_assert(sizeof(ASTNode) == 0,
                    "'ASTNode' is not a non-terminal that can be discarded");
      llvm_unreachable("does not compile");
    }
  }

  /// Returns the probability table keyed by 'Key' in 'context', by dispatching
  /// to the 'get*ProbabilityTable' method corresponding to it.
  ///
  /// Unlike the adaptors above this one dispatches on the key of the table
  /// rather than on an AST node, there being one table per set of AST nodes the
  /// generator picks from rather than one per AST node.
  template <typename Key, typename Target = Self>
  ProbabilityTable<Key> getProbabilityTable(const TypingContext &context) {
    Target &target = static_cast<Target &>(*this);
    if constexpr (std::is_same_v<Key, ExpressionKey>)
      return target.Target::getExpressionProbabilityTable(context);
    else if constexpr (std::is_same_v<Key, StatementKey>)
      return target.Target::getStatementProbabilityTable(context);
    else {
      static_assert(sizeof(Key) == 0, "'Key' does not key a probability table");
      llvm_unreachable("does not compile");
    }
  }

private:
  Self &self() { return static_cast<Self &>(*this); }

  const Self &self() const { return static_cast<const Self &>(*this); }
};

/// A noop-system which uses all the default implementations in 'TypeSystem'.
/// Puts no constraints onto the base generator.
class NoopTypeSystem final : public TypeSystem<std::monostate, NoopTypeSystem> {
public:
  ~NoopTypeSystem() override;
};

} // namespace dynamatic::gen

#endif
