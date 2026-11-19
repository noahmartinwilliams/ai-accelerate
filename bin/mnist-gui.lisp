#!/bin/sbcl --script

(load (merge-pathnames "quicklisp/setup.lisp" (user-homedir-pathname)))
(ql:quickload '("ltk" "cffi"))
(cffi:define-foreign-library libai-accelerate (:unix "./libHSai-accelerate.so.0.1.0.0") (t (:default "libai-accelerate")))
(cffi:use-foreign-library libai-accelerate)
(cffi:defcfun ("hs_init" hs-init) :void (argc :int) (argv :pointer))
(cffi:defcfun ("hs_exit" hs-exit) :void)
(cffi:defcfun ("loadANNSTDouble" loadANNSTDouble) :pointer (str :pointer))
(ltk:with-ltk () (ltk:pack (make-instance 'ltk:button :text "Ready" :command (lambda () (format t "Clicked!~%")))))
