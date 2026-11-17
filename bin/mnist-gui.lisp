#!/bin/sbcl --script

(load (merge-pathnames "quicklisp/setup.lisp" (user-homedir-pathname)))
(ql:quickload '("ltk" "cffi"))
(cffi:define-foreign-library libai-accelerate (:unix "./libai-accelerate.so") (t (:default "libai-accelerate")))
(cffi:use-foreign-library libai-accelerate)
(cffi:defcfun ("hs_init" hs-init) :void (argc :int) (argv :pointer))
(cffi:defcfun ("hs_exit" hs-exit) :void)
(cffi:defcfun ("
(ltk:with-ltk () (ltk:pack (make-instance 'ltk:button :text "Ready" :command (lambda () (format t "Clicked!~%")))))
