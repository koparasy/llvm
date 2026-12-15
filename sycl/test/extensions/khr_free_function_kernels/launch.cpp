// RUN: %clangxx -fsycl -fsyntax-only -D__DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS -Xclang -verify %s
// expected-no-diagnostics

// Checks that the sycl_khr_free_function_kernels launch functions accept the
// kernels and arguments the extension allows: launch_grouped launches a kernel
// with or without a leading nd_item parameter, which is not passed, and the
// kernel may be named directly. Also checks that the
// sycl_khr_free_function_commands overloads still accept a lambda.

#include <sycl/sycl.hpp>

#ifndef SYCL_KHR_FREE_FUNCTION_KERNELS
#error "SYCL_KHR_FREE_FUNCTION_KERNELS is not defined"
#endif

namespace khr = sycl::khr;

SYCL_KHR_KERNEL()
void plain(float *p, float v) {}

SYCL_KHR_KERNEL()
void with_item(sycl::nd_item<1> it, float *p, float v) {}

SYCL_KHR_KERNEL()
void with_const_item(const sycl::nd_item<2> it, float *p) {}

template <int Dims, typename T>
SYCL_KHR_KERNEL()
void fill(sycl::nd_item<Dims> it, T *p, T v) {}

SYCL_KHR_KERNEL()
void no_args() {}

SYCL_KHR_KERNEL()
void only_item(sycl::nd_item<3>) {}

// Overloads with and without a leading nd_item; a cast selects one.
SYCL_KHR_KERNEL()
void iota(sycl::nd_item<1>, float *) {}
SYCL_KHR_KERNEL()
void iota(float *) {}

namespace user {
struct buf {
  float *p;
};
} // namespace user

// The kernel is declared after the template and found by argument-dependent
// lookup at the point of instantiation.
template <typename T> void launch_by_adl(sycl::queue q, T b) {
  khr::launch_task(q, late, b);
}

namespace user {
SYCL_KHR_KERNEL()
void late(buf) {}
} // namespace user

void test(sycl::queue q, sycl::handler &h, float *f, int *i, user::buf b) {
  sycl::range<1> g1{8}, l1{4};
  sycl::range<2> g2{8, 8}, l2{4, 4};
  sycl::range<3> g3{8, 8, 8}, l3{4, 4, 4};

  khr::launch_task(q, khr::kernel_function<plain>, f, 1.0f);
  khr::launch_task(h, khr::kernel_function<plain>, f, 1);
  khr::launch_task(q, khr::kernel_function<no_args>);

  // A kernel without a leading nd_item.
  khr::launch_grouped(q, g1, l1, khr::kernel_function<plain>, f, 1.0f);
  khr::launch_grouped(h, g2, l2, khr::kernel_function<plain>, f, 1.0f);
  khr::launch_grouped(q, g1, l1, khr::kernel_function<no_args>);

  // A kernel with a leading nd_item, which is not passed.
  khr::launch_grouped(q, g1, l1, khr::kernel_function<with_item>, f, 1.0f);
  khr::launch_grouped(h, g1, l1, khr::kernel_function<with_item>, f, 1);
  khr::launch_grouped(q, g2, l2, khr::kernel_function<with_const_item>, f);
  khr::launch_grouped(q, g2, l2, khr::kernel_function<fill<2, int>>, i, 1);
  khr::launch_grouped(h, g1, l1, khr::kernel_function<fill<1, float>>, f, 1.0f);
  khr::launch_grouped(q, g3, l3, khr::kernel_function<only_item>);

  khr::launch_grouped(
      q, g1, l1,
      khr::kernel_function<static_cast<void (*)(sycl::nd_item<1>, float *)>(
          iota)>,
      f);
  khr::launch_grouped(
      q, g1, l1, khr::kernel_function<static_cast<void (*)(float *)>(iota)>, f);

  // The kernel may be named directly, with or without a leading nd_item.
  khr::launch_task(q, plain, f, 1.0f);
  khr::launch_task(h, plain, f, 1);
  khr::launch_task(q, no_args);
  khr::launch_grouped(q, g1, l1, plain, f, 1.0f);
  khr::launch_grouped(h, g2, l2, plain, f, 1.0f);
  khr::launch_grouped(q, g1, l1, with_item, f, 1.0f);
  khr::launch_grouped(h, g1, l1, with_item, f, 1);
  khr::launch_grouped(q, g2, l2, with_const_item, f);
  khr::launch_grouped(q, g3, l3, only_item);
  // The dimensions of the nd_item are those of the range.
  khr::launch_grouped(q, g2, l2, fill, i, 1);
  khr::launch_grouped(h, g1, l1, fill, f, 1.0f);
  launch_by_adl(q, b);

  khr::launch_grouped(q, g1, l1, [=](sycl::nd_item<1>) {});
  khr::launch_grouped(h, g1, l1, [=](sycl::nd_item<1>) {});
  khr::launch_task(q, [=]() {});
  khr::launch_task(h, [=]() {});
}
