// RUN: %clang_cc1 -fsycl-is-device -std=c++17 -fno-spell-checking -fsyntax-only -verify=expected,device %s
// RUN: %clang_cc1 -fsycl-is-host -std=c++17 -fno-spell-checking -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -fsycl-is-device -std=c++20 -fno-spell-checking -fsyntax-only -verify=expected,device %s
// RUN: %clang_cc1 -fsycl-is-host -std=c++20 -fno-spell-checking -fsyntax-only -verify=expected %s

// An argument for a parameter declared [[clang::sycl_kernel_name]] may name a
// free function kernel: the kernel is resolved the way the call
// kernel-name(args...) would be, with the arguments that follow it, and the
// argument is replaced by a value of the parameter's class template
// specialized for the selected kernel, before overload resolution of the
// launch call.

#define KERNEL                                                                 \
  [[__sycl_detail__::add_ir_attributes_function("sycl-khr-kernel", 1)]]

template <auto *F> struct kernel_function_s {};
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

// expected-error@+1 {{parameter declared 'sycl_kernel_name' has type 'int', which is not a specialization of a class template}}
void bad_param(queue, [[clang::sycl_kernel_name]] int);

// expected-warning@+1 {{'clang::sycl_kernel_name' attribute only applies to parameters}}
[[clang::sycl_kernel_name]] int not_a_param;
