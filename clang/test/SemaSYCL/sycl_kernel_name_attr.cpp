// RUN: %clang_cc1 -fsycl-is-device -std=c++17 -fno-spell-checking -fsyntax-only -verify=expected,device %s
// RUN: %clang_cc1 -fsycl-is-host -std=c++17 -fno-spell-checking -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -fsycl-is-device -std=c++20 -fno-spell-checking -fsyntax-only -verify=expected,device %s
// RUN: %clang_cc1 -fsycl-is-host -std=c++20 -fno-spell-checking -fsyntax-only -verify=expected %s

// An argument for a parameter declared [[clang::sycl_kernel_name]] may name a
// free function kernel: the kernel is resolved the way the call
// kernel-name(args...) would be, with the arguments that follow it, and the
// argument is replaced by a value of the parameter's class template
// specialized for the selected kernel, before overload resolution of the
// launch call. With a type argument, the kernel may instead take a leading
// parameter of that type, which the launch provides; the type may name the
// launch function's template parameters, deduced from the arguments that
// precede the kernel.

#define KERNEL                                                                 \
  [[__sycl_detail__::add_ir_attributes_function("sycl-khr-kernel", 1)]]

// The class template of a [[clang::sycl_kernel_name]] parameter's type is
// marked as the SYCL kernel function type (checked by the device compilation,
// which keeps the marker); a forward declaration may precede the marked
// definition.
template <auto *F> struct kernel_function_s;
template <auto *F>
struct [[__sycl_detail__::sycl_type(kernel_function)]] kernel_function_s {};
template <auto *F> constexpr kernel_function_s<F> kernel_function{};

struct queue {};
struct props {};

// The launch functions return their selector so that the tests can check which
// kernel a launch resolved with decltype. The kernel follows an optional
// property list.
template <auto *F, typename... Args>
kernel_function_s<F> launch(queue, [[clang::sycl_kernel_name]]
                                   kernel_function_s<F>,
                            Args &&...) {
  return {};
}
template <auto *F, typename... Args>
kernel_function_s<F> launch(queue, props, [[clang::sycl_kernel_name]]
                                          kernel_function_s<F>,
                            Args &&...) {
  return {};
}
template <typename T, typename U> constexpr bool is_same_v = false;
template <typename T> constexpr bool is_same_v<T, T> = true;
#define LAUNCHES(L, ...) is_same_v<decltype(L), kernel_function_s<__VA_ARGS__>>

KERNEL void plain(int *, float) {} // #plain
KERNEL void over(int *) {}
KERNEL void over(float *) {}
template <typename T> KERNEL void tmpl(T *) {}
void notkernel(int *) {} // device-note {{declared here}}
struct M {
  // device-error@+1 {{static class method cannot be used to define a SYCL kernel free function kernel}}
  KERNEL static void sm(int *) {}
};

namespace ns {
struct S {};
KERNEL void adl(S) {}
} // namespace ns

void names(queue q, int *i, float *f) {
  static_assert(LAUNCHES(launch(q, plain, i, 1.0f), plain));
  // An overload set is resolved by the arguments.
  static_assert(LAUNCHES(launch(q, over, i), static_cast<void (*)(int *)>(over)));
  static_assert(LAUNCHES(launch(q, over, f), static_cast<void (*)(float *)>(over)));
  // The kernel may follow a property list.
  static_assert(LAUNCHES(launch(q, props{}, plain, i, 1.0f), plain));
  static_assert(LAUNCHES(launch(q, props{}, over, f), static_cast<void (*)(float *)>(over)));
  // Template-ids and argument-dependent lookup.
  static_assert(LAUNCHES(launch(q, tmpl<int>, i), tmpl<int>));
  static_assert(LAUNCHES(launch(q, tmpl, f), tmpl<float>));
  static_assert(LAUNCHES(launch(q, adl, ns::S{}), ns::adl));
  // A selector is passed through unchanged.
  static_assert(LAUNCHES(launch(q, kernel_function<plain>, i, 1.0f), plain));
}

template <typename T> auto dependent(queue q, T *p) {
  return launch(q, tmpl, p);
}
static_assert(LAUNCHES(dependent(queue{}, (int *)nullptr), tmpl<int>));

void errors(queue q, int *i) {
  // device-error@+1 {{function 'notkernel' is not a SYCL free function kernel}}
  launch(q, notkernel, i);
  // expected-error@+1 {{kernel argument must name a SYCL free function kernel}}
  launch(q, M::sm, i);
  // expected-error@+1 {{use of undeclared identifier 'undeclared'}}
  launch(q, plain, i, undeclared);
  // expected-error@+1 {{use of undeclared identifier 'nokernel'}}
  launch(q, nokernel, i);
  // Parentheses suppress argument-dependent lookup.
  // expected-error@+1 {{use of undeclared identifier 'adl'}}
  launch(q, (adl), ns::S{});
  // expected-error@+1 {{no matching function for call to 'plain'}}
  launch(q, plain, i);
  // expected-note@#plain {{candidate function not viable}}
}

// The parameter's type must specialize the kernel function class template.
// expected-error@+1 {{parameter declared 'sycl_kernel_name' has type 'int', which is not a specialization of a SYCL kernel function class template}}
void bad_param(queue, [[clang::sycl_kernel_name]] int);
template <auto *F> struct unmarked_s {};
// device-error@+2 {{parameter declared 'sycl_kernel_name' has type 'unmarked_s<F>', which is not a specialization of a SYCL kernel function class template}}
template <auto *F>
void unmarked_param(queue, [[clang::sycl_kernel_name]] unmarked_s<F>);
template <auto *F>
struct [[__sycl_detail__::sycl_type(kernel_function)]] other_kernel_function_s {};

// Overloads that take the kernel at the same position must agree on the class
// template of its parameter.
template <auto *F>
void mismatch(queue, [[clang::sycl_kernel_name]] kernel_function_s<F>, int *); // #mismatch1
template <auto *F>
void mismatch(queue, [[clang::sycl_kernel_name]] other_kernel_function_s<F>, float *); // #mismatch2
void mismatched(queue q, int *i) {
  // expected-error@+3 {{overloads of 'mismatch' take different kernel function types for argument 2}}
  // expected-note@#mismatch1 {{kernel function parameter of type 'kernel_function_s<F>' declared here}}
  // expected-note@#mismatch2 {{kernel function parameter of type 'other_kernel_function_s<F>' declared here}}
  mismatch(q, plain, i);
}

// expected-warning@+1 {{'clang::sycl_kernel_name' attribute only applies to parameters}}
[[clang::sycl_kernel_name]] int not_a_param;

namespace grouped {
template <int D> struct range {};
template <int D> struct nd_item {
  nd_item() = delete;
};

// A grouped launch: the kernel may take a leading nd_item<D> for a launch
// over range<D>.
template <auto *F, int D, typename... Args>
kernel_function_s<F> launch(queue, range<D>,
                            [[clang::sycl_kernel_name(nd_item<D>)]]
                            kernel_function_s<F>,
                            Args &&...) {
  return {};
}

KERNEL void with_item(nd_item<1>, float *, float) {} // #with_item
KERNEL void without_item(float *, float) {}
template <int D, typename T> KERNEL void dims(nd_item<D>, T *) {}
template <typename T> KERNEL void any(T, float *) {}
KERNEL void both(nd_item<1>, float *) {} // #both1
KERNEL void both(float *) {}             // #both2
KERNEL void item2(nd_item<2>, float *) {} // #item2

void launches(queue q, range<1> r1, range<2> r2, float *f, int *i) {
  // The leading nd_item is provided by the launch.
  static_assert(LAUNCHES(launch(q, r1, with_item, f, 1.0f), with_item));
  static_assert(LAUNCHES(launch(q, r1, without_item, f, 1.0f), without_item));
  // Its dimensions are those of the range.
  static_assert(LAUNCHES(launch(q, r2, dims, i), dims<2, int>));
  static_assert(LAUNCHES(launch(q, r1, any, f), any<nd_item<1>>));
  // A cast selects one of the overloads in the explicit form.
  static_assert(
      LAUNCHES(launch(q, r1,
                      kernel_function<static_cast<void (*)(nd_item<1>, float *)>(
                          both)>,
                      f),
               static_cast<void (*)(nd_item<1>, float *)>(both)));
  static_assert(LAUNCHES(
      launch(q, r1, kernel_function<static_cast<void (*)(float *)>(both)>, f),
      static_cast<void (*)(float *)>(both)));
}

void errors(queue q, range<1> r1, float *f) {
  // Both forms select a kernel.
  // expected-error@+4 {{free function kernel 'both' is ambiguous: it can be launched with or without a leading argument of type 'nd_item<1>'}}
  // expected-note@#both1 {{candidate kernel 'both' of type 'void (nd_item<1>, float *)'}}
  // expected-note@#both2 {{candidate kernel 'both' of type 'void (float *)'}}
  // expected-note@+1 {{use 'kernel_function<static_cast<...>(both)>' to select a kernel}}
  launch(q, r1, both, f);
  // A cast is not a name.
  // expected-error@+1 {{kernel argument must name a SYCL free function kernel; to pass a function pointer or to select an overload, use 'kernel_function<...>'}}
  launch(q, r1, static_cast<void (*)(float *)>(both), f);
  // The kernel's nd_item has other dimensions than the range.
  // expected-error@+3 {{no matching function for call to 'item2'}}
  // expected-note@#item2 {{candidate function not viable: no known conversion from 'nd_item<1>' to 'nd_item<2>' for 1st argument}}
  // expected-note@+1 {{free function kernel 'item2' is resolved as if called with a leading argument of type 'nd_item<1>'}}
  launch(q, r1, item2, f);
  // Without a type argument, the launch provides no nd_item.
  // expected-error@+2 {{no matching function for call to 'with_item'}}
  // expected-note@#with_item {{candidate function not viable}}
  ::launch(q, with_item, f, 1.0f);
}
} // namespace grouped
