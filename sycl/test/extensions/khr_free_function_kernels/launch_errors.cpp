// RUN: %clangxx -fsycl -fsyntax-only -D__DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS -Xclang -verify -Xclang -verify-ignore-unexpected=note %s

// Checks that the sycl_khr_free_function_kernels launch functions reject
// arguments that do not match the kernel, including an argument passed for the
// kernel's leading nd_item, and a kernel named directly that is ambiguous or
// does not match the launch.

#include <sycl/sycl.hpp>

namespace khr = sycl::khr;
namespace syclexp = sycl::ext::oneapi::experimental;

SYCL_KHR_KERNEL()
void plain(float *p) {}

SYCL_KHR_KERNEL()
void with_item(sycl::nd_item<1> it, float *p) {}

SYCL_KHR_KERNEL()
void iota(sycl::nd_item<1>, float *p) {}
SYCL_KHR_KERNEL()
void iota(float *p) {}

SYCL_KHR_KERNEL()
void iota2(sycl::nd_item<2>, float *p) {}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void oneapi_kernel(float *p) {}

void test(sycl::queue q, sycl::nd_item<1> it, float *f, int *i) {
  sycl::range<1> g1{8}, l1{4};
  sycl::range<2> g2{8, 8}, l2{4, 4};

  // Argument of the wrong type.
  khr::launch_task(q, khr::kernel_function<plain>, i); // expected-error {{no matching function for call to 'launch_task'}}
  khr::launch_grouped(q, g1, l1, khr::kernel_function<plain>, i); // expected-error {{no matching function for call to 'launch_grouped'}}
  khr::launch_grouped(q, g1, l1, khr::kernel_function<with_item>, i); // expected-error {{no matching function for call to 'launch_grouped'}}
  // The leading nd_item is not an argument of the launch.
  khr::launch_grouped(q, g1, l1, khr::kernel_function<with_item>, it, f); // expected-error {{no matching function for call to 'launch_grouped'}}
  // The dimensions of the launch differ from those of the kernel's nd_item.
  khr::launch_grouped(q, g2, l2, khr::kernel_function<with_item>, f); // expected-error {{no matching function for call to 'launch_grouped'}}
  // A single task has no nd_item.
  khr::launch_task(q, khr::kernel_function<with_item>, f); // expected-error {{no matching function for call to 'launch_task'}}
  khr::launch_task(q, khr::kernel_function<with_item>, it, f); // expected-error {{no matching function for call to 'launch_task'}}

  // A kernel named directly: both forms select a kernel.
  khr::launch_grouped(q, g1, l1, iota, f); // expected-error {{free function kernel 'iota' is ambiguous: it can be launched with or without a leading argument of type 'nd_item<1>'}}
  // A cast is not a name; it selects a kernel with kernel_function.
  khr::launch_grouped(q, g1, l1, static_cast<void (*)(float *)>(iota), f); // expected-error {{kernel argument must name a SYCL free function kernel}}
  khr::launch_grouped(q, g1, l1, khr::kernel_function<static_cast<void (*)(sycl::nd_item<2>, float *)>(iota2)>, f); // expected-error {{no matching function for call to 'launch_grouped'}}
  // The kernel's nd_item has other dimensions than the range.
  khr::launch_grouped(q, g1, l1, iota2, f); // expected-error {{no matching function for call to 'iota2'}}
  // A single task has no nd_item.
  khr::launch_task(q, with_item, f); // expected-error {{no matching function for call to 'with_item'}}

#ifndef __SYCL_DEVICE_ONLY__
  // Only the host compilation knows which functions are SYCL_KHR_KERNEL
  // kernels.
  khr::launch_task(q, khr::kernel_function<oneapi_kernel>, f); // expected-error {{no matching function for call to 'launch_task'}}
#endif
}
